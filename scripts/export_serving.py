"""Train the chosen model on ALL interactions and load the serving tables into PostgreSQL.

    python scripts/export_serving.py --model als              # settings from results/eval_timestamp.json
    python scripts/export_serving.py --model recent_popular --k 20

Writes items, recommendations (top-k per known user), item_neighbors (ItemKNN),
fallback (RecentPopular, for cold-start users) and a model_versions row, then
makes that version active. Old versions stay until deleted (ON DELETE CASCADE).
Needs DATABASE_URL and the schema in sql/schema.sql.
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys import data_amazon as da  # noqa: E402
from recsys.models import ALS, ItemKNN, Popular, RecentPopular  # noqa: E402
from recsys.data_amazon import item_kind, item_system  # noqa: E402
from recsys.ranker import item_categories  # noqa: E402

MODELS = {"als": ALS, "item_knn": ItemKNN, "recent_popular": RecentPopular, "popular": Popular}


def best_params(model: str, split: str = "timestamp") -> tuple[dict, dict]:
    f = REPO / "results" / f"eval_{split}.json"
    if not f.exists():
        return {}, {}
    m = json.loads(f.read_text())["models"].get(model, {})
    return m.get("best_params", {}), m.get("test", {})


def copy_rows(cur, table: str, cols: list[str], df: pd.DataFrame):
    # missing values are written as \N and read back as NULL; an empty string stays ''.
    # (CSV COPY's default turns an empty field into NULL, which breaks NOT NULL columns
    # such as items.title for products with no title.)
    buf = io.StringIO()
    df[cols].to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    with cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
        cp.write(buf.read())


def build_tables(all_df: pd.DataFrame, meta: pd.DataFrame | None, model_name: str, params: dict, k: int):
    model = MODELS[model_name](**params).fit(all_df)
    users = list(model.user_ids)
    recs = model.recommend(users, k=k)
    rec_rows = pd.DataFrame([(u, r + 1, i) for u, items in recs.items() for r, i in enumerate(items)],
                            columns=["user_id", "rank", "item_id"])
    knn = ItemKNN(**best_params("item_knn")[0]).fit(all_df)
    nb = []
    for row in range(knn.sim.shape[0]):
        s, e = knn.sim.indptr[row], knn.sim.indptr[row + 1]
        idx, val = knn.sim.indices[s:e], knn.sim.data[s:e]
        order = val.argsort()[::-1][:k]
        nb += [(knn.item_ids[row], r + 1, knn.item_ids[idx[j]], float(val[j])) for r, j in enumerate(order)]
    neighbors = pd.DataFrame(nb, columns=["item_id", "rank", "neighbor_id", "score"])
    fb_model = RecentPopular(**best_params("recent_popular")[0]).fit(all_df)
    fb_items = [fb_model.item_ids[i] for i in fb_model.pop.argsort()[::-1][:100]]
    fallback = pd.DataFrame({"rank": range(1, len(fb_items) + 1), "item_id": fb_items})
    ids = sorted(set(all_df["itemId"]))
    items = pd.DataFrame({"item_id": ids})
    if meta is not None:
        cats = item_categories(meta)
        m = meta.set_index("itemId")
        items["title"] = items["item_id"].map(m["title"]).fillna("")
        items["main_category"] = items["item_id"].map(m["main_category"])
        items["platform"] = items["item_id"].map(cats)
        items["price"] = items["item_id"].map(m["price"])
        items["image_url"] = items["item_id"].map(m["image_url"]) if "image_url" in m else None
        cat = items["item_id"].map(m["categories"])
        items["kind"] = [item_kind(c, t) for c, t in zip(cat, items["title"])]
        systems = [item_system(c) for c in cat]
        items["system"], items["system_older"] = [s if isinstance(s, str) else None for s, _ in systems], [o for _, o in systems]
    else:
        items["title"], items["main_category"], items["platform"], items["price"] = "", None, None, None
        items["image_url"], items["kind"], items["system"], items["system_older"] = None, None, None, False
    return items, rec_rows, neighbors, fallback


def load_item_info(cur, details: list[dict], stats: pd.DataFrame) -> None:
    """Replace item_details and item_stats (product page). Runs inside the caller's transaction."""
    import json
    cur.execute("DELETE FROM item_details")
    cur.execute("DELETE FROM item_stats")
    cols = ["item_id", "description", "features", "release_date", "date_source", "rated", "publisher", "manufacturer"]
    with cur.copy(f"COPY item_details ({', '.join(cols)}) FROM STDIN") as cp:
        for d in details:
            cp.write_row([json.dumps(d[c]) if c == "features" else d[c] for c in cols])
    cur.execute("CREATE TEMP TABLE ratings (item_id TEXT, rating REAL, rating_count INTEGER) ON COMMIT DROP")
    with cur.copy("COPY ratings (item_id, rating, rating_count) FROM STDIN") as cp:
        for d in details:
            cp.write_row((d["item_id"], d.get("rating"), d.get("rating_count")))
    cur.execute("""UPDATE items SET rating = r.rating, rating_count = r.rating_count
                   FROM ratings r WHERE items.item_id = r.item_id""")
    with cur.copy("COPY item_stats (item_id, reviews, mean_rating, first_review, last_review, recent_reviews) FROM STDIN") as cp:
        for r in stats.itertuples(index=False):
            cp.write_row((r.item_id, int(r.reviews), float(r.mean_rating), r.first_review, r.last_review,
                          int(r.recent_reviews)))


TRENDING_GROUPS = {"game": {"game"}, "hardware": {"console", "accessory"}}


def build_trending(all_df: pd.DataFrame, kinds: pd.Series, n: int = 100) -> pd.DataFrame:
    """Recency popularity (the fallback model) split by product group. kinds: item_id -> kind."""
    model = RecentPopular(**best_params("recent_popular")[0]).fit(all_df)
    order = [model.item_ids[i] for i in model.pop.argsort(kind="stable")[::-1]]
    rows = []
    for group, members in TRENDING_GROUPS.items():
        picked = [i for i in order if kinds.get(i) in members][:n]
        rows += [(group, r + 1, i) for r, i in enumerate(picked)]
    return pd.DataFrame(rows, columns=["kind", "rank", "item_id"])


def load(conn, items, recs, neighbors, fallback, model: str, params: dict, metrics: dict,
         version: str | None = None, trending: pd.DataFrame | None = None) -> str:
    """Write one model version in a single transaction and make it the active one."""
    cur = conn.cursor()
    cur.execute((REPO / "sql" / "schema.sql").read_text())
    n = cur.execute("SELECT count(*) FROM model_versions").fetchone()[0]
    version = version or f"v{n + 1}"
    cur.execute("CREATE TEMP TABLE items_new (LIKE items INCLUDING DEFAULTS) ON COMMIT DROP")
    cur.execute("ALTER TABLE items_new DROP COLUMN search")
    for col, default in (("kind", None), ("system", None), ("system_older", False)):
        if col not in items:
            items = items.assign(**{col: default})
    cols = ["item_id", "title", "main_category", "platform", "price", "image_url", "kind", "system", "system_older"]
    copy_rows(cur, "items_new", cols, items)
    cur.execute(f"""INSERT INTO items ({", ".join(cols)})
                   SELECT {", ".join(cols)} FROM items_new
                   ON CONFLICT (item_id) DO UPDATE SET title = EXCLUDED.title,
                       main_category = EXCLUDED.main_category, platform = EXCLUDED.platform,
                       price = EXCLUDED.price, image_url = EXCLUDED.image_url, kind = EXCLUDED.kind,
                       system = EXCLUDED.system, system_older = EXCLUDED.system_older""")
    cur.execute("""INSERT INTO model_versions (version, model, params, metrics, trained_on)
                   VALUES (%s, %s, %s, %s, %s)""",
                (version, model, json.dumps(params), json.dumps(metrics),
                 "all interactions of the timestamp split (train+valid+test)"))
    for name, df, cols in [
            ("recommendations", recs.assign(model_version=version), ["model_version", "user_id", "rank", "item_id"]),
            ("item_neighbors", neighbors.assign(model_version=version),
             ["model_version", "item_id", "rank", "neighbor_id", "score"]),
            ("fallback", fallback.assign(model_version=version), ["model_version", "rank", "item_id"])]:
        copy_rows(cur, name, cols, df)
    if trending is not None and len(trending):
        copy_rows(cur, "trending", ["model_version", "kind", "rank", "item_id"], trending.assign(model_version=version))
    # switch the active version in the same transaction: readers never see a half-loaded model.
    # two steps: the partial unique index allows only one TRUE row at any moment
    cur.execute("UPDATE model_versions SET is_active = FALSE WHERE is_active")
    cur.execute("UPDATE model_versions SET is_active = TRUE WHERE version = %s", (version,))
    conn.commit()
    return version


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="als", choices=sorted(MODELS))
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--version", help="default: next vN")
    args = ap.parse_args()
    import psycopg

    parts = da.load_split("timestamp", da.CATEGORY)
    all_df = pd.concat(parts.values(), ignore_index=True)      # serving uses every interaction
    meta = da.load_meta(da.CATEGORY, items=set(all_df["itemId"])) if da.meta_path().exists() else None
    params, metrics = best_params(args.model)
    items, recs, neighbors, fallback = build_tables(all_df, meta, args.model, params, args.k)
    trending = build_trending(all_df, items.set_index("item_id")["kind"]) if meta is not None else None

    with psycopg.connect(os.environ.get("DATABASE_URL", "postgresql://recsys:recsys@localhost:5432/recsys")) as conn:
        version = load(conn, items, recs, neighbors, fallback, args.model, params, metrics, args.version, trending)
    print(f"Loaded {version} ({args.model}): {len(recs):,} recommendations, {len(neighbors):,} neighbors, "
          f"{len(items):,} items; now active.")


if __name__ == "__main__":
    main()
