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
        conn.execute("DROP TABLE IF EXISTS fallback, item_neighbors, recommendations, items, model_versions CASCADE")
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
