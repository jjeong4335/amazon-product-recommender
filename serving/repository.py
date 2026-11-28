"""PostgreSQL implementation of serving.service.Repository (psycopg 3). Plain SQL, no ORM."""
import os

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

DSN = os.environ.get("DATABASE_URL", "postgresql://recsys:recsys@localhost:5432/recsys")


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
            """SELECT r.rank, r.item_id, i.title, i.platform, r.score
               FROM recommendations r JOIN items i USING (item_id)
               WHERE r.model_version = %s AND r.user_id = %s AND r.rank <= %s
               ORDER BY r.rank""", (version, user_id, k))

    def fallback(self, version, k):
        return self._all(
            """SELECT f.rank, f.item_id, i.title, i.platform
               FROM fallback f JOIN items i USING (item_id)
               WHERE f.model_version = %s AND f.rank <= %s ORDER BY f.rank""", (version, k))

    def neighbors(self, version, item_id, k):
        known = self._all("SELECT 1 FROM items WHERE item_id = %s", (item_id,))
        if not known:
            return None
        return self._all(
            """SELECT n.rank, n.neighbor_id AS item_id, i.title, i.platform, n.score
               FROM item_neighbors n JOIN items i ON i.item_id = n.neighbor_id
               WHERE n.model_version = %s AND n.item_id = %s AND n.rank <= %s
               ORDER BY n.rank""", (version, item_id, k))

    def search(self, query, k):
        # full-text search on titles (GIN index); ranked by ts_rank
        return self._all(
            """SELECT item_id, title, platform, ts_rank(search, q) AS score
               FROM items, websearch_to_tsquery('english', %s) q
               WHERE search @@ q ORDER BY score DESC, item_id LIMIT %s""", (query, k))

    def ping(self) -> bool:
        try:
            self._all("SELECT 1", ())
            return True
        except psycopg.Error:
            return False
