"""PostgreSQL implementation of serving.service.Repository (psycopg 3). Plain SQL, no ORM."""
import os

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

DSN = os.environ.get("DATABASE_URL", "postgresql://recsys:recsys@localhost:5432/recsys")


# platform families for the filter; older systems belong to their family (PS2 -> PlayStation)
FAMILY_SQL = r"""CASE WHEN i.system ~* '(playstation|psp|vita)' THEN 'playstation'
                      WHEN i.system ~* 'xbox' THEN 'xbox'
                      WHEN i.system ~* '(nintendo|wii|game ?boy|gamecube|\mnes\M|n64|switch)' THEN 'nintendo'
                      WHEN i.system = 'PC' THEN 'pc'
                      WHEN i.system IS NOT NULL THEN 'etc' END"""


class PostgresRepository:
    def __init__(self, dsn: str = DSN, min_size: int = 1, max_size: int = 10):
        self.pool = ConnectionPool(dsn, min_size=min_size, max_size=max_size,
                                   kwargs={"row_factory": dict_row}, open=True)

    def _all(self, sql: str, params: tuple) -> list[dict]:
        with self.pool.connection() as conn:
            return conn.execute(sql, params).fetchall()

    def active_version(self) -> str | None:
        rows = self._all("SELECT version FROM model_versions WHERE is_active", ())
        return rows[0]["version"] if rows else None

    def recommendations(self, version, user_id, k):
        return self._all(
            """SELECT r.rank, r.item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count, r.score
               FROM recommendations r JOIN items i USING (item_id)
               WHERE r.model_version = %s AND r.user_id = %s AND r.rank <= %s
               ORDER BY r.rank""", (version, user_id, k))

    def fallback(self, version, k):
        return self._all(
            """SELECT f.rank, f.item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count
               FROM fallback f JOIN items i USING (item_id)
               WHERE f.model_version = %s AND f.rank <= %s ORDER BY f.rank""", (version, k))

    def trending(self, version, kind, k):
        return self._all(
            """SELECT t.rank, t.item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count
               FROM trending t JOIN items i USING (item_id)
               WHERE t.model_version = %s AND t.kind = %s AND t.rank <= %s ORDER BY t.rank""", (version, kind, k))

    def neighbors(self, version, item_id, k):
        known = self._all("SELECT 1 FROM items WHERE item_id = %s", (item_id,))
        if not known:
            return None
        return self._all(
            """SELECT n.rank, n.neighbor_id AS item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count, n.score
               FROM item_neighbors n JOIN items i ON i.item_id = n.neighbor_id
               WHERE n.model_version = %s AND n.item_id = %s AND n.rank <= %s
               ORDER BY n.rank""", (version, item_id, k))

    def search(self, query, k, any_term=False):
        # full-text search on titles (GIN index); ranked by ts_rank.
        # default: every word must match (websearch syntax); any_term: at least one word
        # matches, which is what hybrid search uses so long queries still return results
        q = ("replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery" if any_term
             else "websearch_to_tsquery('english', %s)")
        return self._all(
            f"""SELECT item_id, title, platform, image_url, rating::float8 AS rating, rating_count, ts_rank(search, t.q) AS score
                FROM items, (SELECT {q} AS q) t
                WHERE search @@ t.q ORDER BY score DESC, item_id LIMIT %s""", (query, k))

    def semantic_search(self, vector, k, exact=False):
        # cosine distance on pgvector; HNSW index unless exact (sequential scan, for measuring ANN recall)
        from serving.embedding import to_pgvector
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SET LOCAL hnsw.ef_search = 100")
            if exact:
                conn.execute("SET LOCAL enable_indexscan = off")
            return conn.execute(
                """SELECT e.item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count, 1 - (e.embedding <=> %s::vector) AS score
                   FROM item_embeddings e JOIN items i USING (item_id)
                   ORDER BY e.embedding <=> %s::vector LIMIT %s""",
                (to_pgvector(vector), to_pgvector(vector), k)).fetchall()

    def browse(self, filters: dict, vector, k):
        """Products matching the filters. With a query vector: nearest titles first, by an exact
        scan, because an approximate index filtered afterwards can return fewer than k rows.
        Without one: most reviewed in the last 180 days of the data first."""
        from serving.embedding import to_pgvector
        conditions = {"system": "i.system = %s", "kind": "i.kind = %s", "rated": "d.rated = %s", "rated_in": "d.rated = ANY(%s)",
                      "family": f"({FAMILY_SQL}) = %s",
                      "year_min": "d.release_date >= make_date(%s, 1, 1)",
                      "year_max": "d.release_date < make_date(%s + 1, 1, 1)", "rating_min": "i.rating >= %s"}
        where = ["i.title <> ''"] + [sql for f, sql in conditions.items() if filters.get(f) is not None]
        params = [filters[f] for f in conditions if filters.get(f) is not None]
        cols = """i.item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count"""
        joins = "LEFT JOIN item_details d USING (item_id) LEFT JOIN item_stats s USING (item_id)"
        if vector is None:
            sql = f"""SELECT {cols} FROM items i {joins} WHERE {" AND ".join(where)}
                      ORDER BY coalesce(s.recent_reviews, 0) DESC, coalesce(s.reviews, 0) DESC, i.item_id LIMIT %s"""
            return self._all(sql, (*params, k))
        sql = f"""SELECT {cols}, 1 - (e.embedding <=> %s::vector) AS score
                  FROM items i JOIN item_embeddings e USING (item_id) {joins}
                  WHERE {" AND ".join(where)} ORDER BY e.embedding <=> %s::vector LIMIT %s"""
        v = to_pgvector(vector)
        with self.pool.connection() as conn, conn.transaction():
            if len(where) > 1:
                conn.execute("SET LOCAL enable_indexscan = off")
            return conn.execute(sql, (v, *params, v, k)).fetchall()

    def facets(self):
        """Filter options with how many products each one has."""
        systems = self._all("""SELECT system, system_older AS older, count(*) AS n FROM items
                               WHERE system IS NOT NULL AND title <> '' GROUP BY system, system_older
                               HAVING count(*) >= 5 ORDER BY system_older, count(*) DESC""", ())
        rated = self._all("""SELECT d.rated, count(*) AS n FROM item_details d JOIN items i USING (item_id)
                             WHERE d.rated IS NOT NULL AND i.kind = 'game' GROUP BY d.rated ORDER BY count(*) DESC""", ())
        kinds = self._all("SELECT kind, count(*) AS n FROM items WHERE kind <> 'other' GROUP BY kind ORDER BY count(*) DESC", ())
        years = self._all("""SELECT extract(year FROM release_date)::int AS year, count(*) AS n FROM item_details
                             WHERE release_date >= '1990-01-01' AND release_date < '2024-01-01'
                             GROUP BY 1 ORDER BY 1""", ())
        return {"systems": systems, "rated": rated, "kinds": kinds, "years": years}

    def has_embeddings(self):
        return bool(self._all("SELECT 1 FROM item_embeddings LIMIT 1", ()))

    def _write(self, sql: str, params: tuple):
        with self.pool.connection() as conn:          # commits on exit
            cur = conn.execute(sql, params)
            return cur.fetchone() if cur.description else cur.rowcount

    # ---- accounts and wishlists --------------------------------------------------------
    def create_user(self, email, password_hash):
        row = self._write("""INSERT INTO users (email, password_hash) VALUES (%s, %s)
                             ON CONFLICT (email) DO NOTHING RETURNING id""", (email, password_hash))
        return row["id"] if row else None

    def user_by_email(self, email):
        rows = self._all("SELECT id, password_hash FROM users WHERE email = %s", (email,))
        return rows[0] if rows else None

    def item(self, item_id):
        rows = self._all(
            """SELECT i.item_id, i.title, i.main_category, i.platform, i.price::float8 AS price, i.image_url, i.kind,
                      i.rating::float8 AS rating, i.rating_count,
                      d.description, coalesce(d.features, '[]'::jsonb) AS features, d.release_date, d.date_source,
                      d.rated, d.publisher, d.manufacturer,
                      s.reviews, s.mean_rating::float8 AS mean_rating, s.first_review, s.last_review
               FROM items i
               LEFT JOIN item_details d USING (item_id)
               LEFT JOIN item_stats s USING (item_id)
               WHERE i.item_id = %s""", (item_id,))
        return rows[0] if rows else None

    def item_exists(self, item_id):
        return bool(self._all("SELECT 1 FROM items WHERE item_id = %s", (item_id,)))

    def wishlist(self, user_id):
        return self._all(
            """SELECT w.item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count, w.added_at
               FROM wishlist w JOIN items i USING (item_id)
               WHERE w.user_id = %s ORDER BY w.added_at DESC, w.item_id""", (user_id,))

    def add_to_wishlist(self, user_id, item_id):
        self._write("""INSERT INTO wishlist (user_id, item_id) VALUES (%s, %s)
                       ON CONFLICT DO NOTHING""", (user_id, item_id))

    def remove_from_wishlist(self, user_id, item_id):
        return self._write("DELETE FROM wishlist WHERE user_id = %s AND item_id = %s", (user_id, item_id)) > 0

    def wishlist_scores(self, version, user_id, k):
        # one aggregation over the stored neighbour lists (top 20 per item):
        # score(item) = sum of similarities to the wishlist items, wishlist itself excluded
        return self._all(
            """SELECT n.neighbor_id AS item_id, i.title, i.platform, i.image_url, i.rating::float8 AS rating, i.rating_count, SUM(n.score::float8) AS score,
                      -- the saved item that contributes most, shown as "because you saved ..."
                      (array_agg(w.item_id ORDER BY n.score DESC, w.item_id))[1] AS because_id
               FROM wishlist w
               JOIN item_neighbors n ON n.model_version = %s AND n.item_id = w.item_id
               JOIN items i ON i.item_id = n.neighbor_id
               WHERE w.user_id = %s
                 AND NOT EXISTS (SELECT 1 FROM wishlist x WHERE x.user_id = w.user_id
                                 AND x.item_id = n.neighbor_id)
               GROUP BY n.neighbor_id, i.title, i.platform, i.image_url, i.rating, i.rating_count
               ORDER BY score DESC, item_id LIMIT %s""", (version, user_id, k))

    def ping(self) -> bool:
        # short pool timeout: readiness checks and scrapes must answer quickly when the database is down
        try:
            with self.pool.connection(timeout=2) as conn:
                conn.execute("SELECT 1")
            return True
        except psycopg.Error:
            return False
