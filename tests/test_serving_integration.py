"""End-to-end against a real PostgreSQL: schema -> load -> queries.
Runs when DATABASE_URL is set (docker compose locally, a postgres service in CI)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")
pytestmark = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not set")

REPO = Path(__file__).resolve().parents[1]


def _export_module():
    spec = importlib.util.spec_from_file_location("export_serving", REPO / "scripts" / "export_serving.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_serving"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def loaded_db(synthetic):
    ex = _export_module()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute("DROP TABLE IF EXISTS item_details, item_stats, trending, item_embeddings, wishlist, users, fallback, item_neighbors, recommendations, items, model_versions CASCADE")
        conn.commit()
        items, recs, nb, fb = ex.build_tables(synthetic, None, "item_knn", {"neighbors": 20, "shrink": 5}, k=10)
        items["title"] = ["Zelda Breath " + i if n % 2 else "Mario Kart " + i for n, i in enumerate(items["item_id"])]
        items.loc[0, "title"] = ""          # real data has products with no title (NOT NULL column)
        items["kind"] = ["game" if n % 3 else "accessory" for n in range(len(items))]
        trending = ex.build_trending(synthetic, items.set_index("item_id")["kind"])
        v1 = ex.load(conn, items, recs, nb, fb, "item_knn", {}, {})
        v2 = ex.load(conn, items, recs, nb, fb, "item_knn", {}, {}, None, trending)    # reload: new version, old kept
    return v1, v2, recs


def test_load_and_query(loaded_db, synthetic):
    from serving.repository import PostgresRepository
    from serving.service import Service

    v1, v2, recs = loaded_db
    svc = Service(PostgresRepository(os.environ["DATABASE_URL"]))
    assert (v1, v2) == ("v1", "v2") and svc.health() == {"status": "ok", "database": True, "model_version": "v2"}
    user = recs["user_id"].iloc[0]
    r = svc.recommend(user, 5)
    expected = recs[recs["user_id"] == user].sort_values("rank")["item_id"].head(5).tolist()
    assert r["source"] == "personalized" and [x["item_id"] for x in r["items"]] == expected
    assert svc.recommend("nobody", 3)["source"] == "fallback_cold_start"
    hits = svc.search("zelda", 5)["items"]
    assert hits and all("Zelda" in h["title"] for h in hits)
    assert len(svc.similar(recs["item_id"].iloc[0], 5)["items"]) <= 5
    some = recs["item_id"].iloc[0]
    assert svc.item(some)["item_id"] == some and len(svc.popular(3)["items"]) == 3
    kinds = {r["item_id"]: r["kind"] for r in svc.repo._all("SELECT item_id, kind FROM items", ())}
    # product page: details and review stats join onto the item; an item without them still loads
    import datetime as dt

    from recsys import item_info
    ex = _export_module()
    with svc.repo.pool.connection() as conn, conn.cursor() as cur:
        ex.load_item_info(cur, [{"item_id": some, "description": "d", "features": ["a", "b"],
                                 "release_date": dt.date(2020, 5, 1), "date_source": "release", "rated": "Teen",
                                 "publisher": "P", "manufacturer": None, "rating": 4.5, "rating_count": 12}],
                           item_info.review_stats(synthetic))
    page = svc.item(some)
    assert page["features"] == ["a", "b"] and page["release_date"] == dt.date(2020, 5, 1) and page["rated"] == "Teen"
    assert page["reviews"] == int((synthetic["itemId"] == some).sum())
    assert (page["rating"], page["rating_count"]) == (4.5, 12)
    assert all("rating" in x for x in svc.popular(5)["items"] + svc.similar(some, 5)["items"])
    # browse: filters without a query, ordered by recent reviews
    with svc.repo.pool.connection() as conn:
        conn.execute("UPDATE items SET system = 'PC', rating = 4.6 WHERE item_id = %s", (some,))
    got = svc.repo.browse({"system": "PC", "rating_min": 4.5}, None, 10)
    assert [x["item_id"] for x in got] == [some]
    assert svc.repo.browse({"year_min": 2020, "rated": "Teen"}, None, 10)[0]["item_id"] == some
    assert svc.repo.browse({"year_min": 2021}, None, 10) == []
    assert "systems" in svc.repo.facets()
    other = next(i for i in kinds if i != some)
    assert svc.item(other)["description"] is None and svc.item(other)["features"] == []
    assert {kinds[x["item_id"]] for x in svc.popular(10, "game")["items"]} == {"game"}
    assert {kinds[x["item_id"]] for x in svc.popular(10, "hardware")["items"]} == {"accessory"}


def test_wishlist_against_postgres(loaded_db):
    """The SQL aggregation gives the same list as recsys.coldstart on the stored neighbours."""
    from serving.auth import JWTTokens
    from serving.repository import PostgresRepository
    from serving.service import Service

    _, v2, recs = loaded_db
    repo = PostgresRepository(os.environ["DATABASE_URL"])
    svc = Service(repo, JWTTokens("t" * 40))
    uid = svc.signup("x@example.com", "password1")["user_id"]
    assert svc.authenticate(svc.login("X@example.com", "password1")["access_token"]) == uid
    picked = recs["item_id"].drop_duplicates().head(2).tolist()
    for i in picked:
        svc.add_to_wishlist(uid, i)
    svc.add_to_wishlist(uid, picked[0])                           # no duplicate row
    assert sorted(x["item_id"] for x in svc.wishlist(uid)["items"]) == sorted(picked)
    r = svc.wishlist_recommendations(uid, 10)
    got = [x["item_id"] for x in r["items"]]
    assert len(got) == 10 and not set(got) & set(picked) and len(set(got)) == 10
    # expected: sum of stored neighbour scores, computed in pandas from the same table
    with repo.pool.connection() as conn:
        nb = conn.execute("SELECT item_id, neighbor_id, score FROM item_neighbors WHERE model_version = %s",
                          (v2,)).fetchall()
    total = {}
    for row in nb:
        if row["item_id"] in picked and row["neighbor_id"] not in picked:
            total[row["neighbor_id"]] = total.get(row["neighbor_id"], 0) + row["score"]
    expected = [i for i, _ in sorted(total.items(), key=lambda x: (-x[1], x[0]))][:10]
    assert got[:len(expected)] == expected
    assert all(x["because"]["item_id"] in picked for x in r["items"][:len(expected)])
    svc.remove_from_wishlist(uid, picked[0])
    assert [x["item_id"] for x in svc.wishlist(uid)["items"]] == [picked[1]]


def test_semantic_search_against_pgvector(loaded_db):
    """Vectors in pgvector: cosine order, exact == HNSW on a small table, hybrid fuses both."""
    import numpy as np

    from serving.embedding import DIM, to_pgvector
    from serving.repository import PostgresRepository
    from serving.service import Service

    repo = PostgresRepository(os.environ["DATABASE_URL"])
    ids = [r["item_id"] for r in repo._all("SELECT item_id FROM items ORDER BY item_id LIMIT 50", ())]
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(len(ids), DIM))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    with repo.pool.connection() as conn:
        conn.execute("DELETE FROM item_embeddings")
        for i, v in zip(ids, vecs):
            conn.execute("INSERT INTO item_embeddings VALUES (%s, 'test', %s::vector)", (i, to_pgvector(v)))
    q = vecs[3] + 0.01 * rng.normal(size=DIM)
    expected = [ids[j] for j in np.argsort(-(vecs @ q))[:5]]
    assert [x["item_id"] for x in repo.semantic_search(q, 5, exact=True)] == expected
    assert [x["item_id"] for x in repo.semantic_search(q, 5)] == expected
    assert repo.has_embeddings()

    class Fixed:
        def embed(self, texts):
            return [q for _ in texts]

    svc = Service(repo, embedder=Fixed())
    assert svc.search("anything", 5, "semantic")["items"][0]["item_id"] == ids[3]
    assert svc.search("zelda", 5, "hybrid")["items"]
    # any_term: a word that matches nothing does not empty the result
    assert repo.search("zelda qqqqq", 5, any_term=True) and not repo.search("zelda qqqqq", 5)
