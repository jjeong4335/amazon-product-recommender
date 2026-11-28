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
        conn.execute("DROP TABLE IF EXISTS wishlist, users, fallback, item_neighbors, recommendations, items, model_versions CASCADE")
        conn.commit()
        items, recs, nb, fb = ex.build_tables(synthetic, None, "item_knn", {"neighbors": 20, "shrink": 5}, k=10)
        items["title"] = ["Zelda Breath " + i if n % 2 else "Mario Kart " + i for n, i in enumerate(items["item_id"])]
        items.loc[0, "title"] = ""          # real data has products with no title (NOT NULL column)
        v1 = ex.load(conn, items, recs, nb, fb, "item_knn", {}, {})
        v2 = ex.load(conn, items, recs, nb, fb, "item_knn", {}, {})    # reload: new version, old kept
    return v1, v2, recs


def test_load_and_query(loaded_db):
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
    svc.remove_from_wishlist(uid, picked[0])
    assert [x["item_id"] for x in svc.wishlist(uid)["items"]] == [picked[1]]
