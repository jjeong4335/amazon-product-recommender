"""Refresh item metadata in an already-loaded serving database, without retraining:
image_url and kind (game / console / accessory / other) from the metadata file, the
per-group trending lists for the active model version, and the product-page details
and review statistics (recsys/item_info.py).

    DATABASE_URL=postgresql://recsys:recsys@localhost:5432/recsys python scripts/update_items.py
"""
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys import data_amazon as da  # noqa: E402
from recsys import item_info  # noqa: E402


def main():
    spec = importlib.util.spec_from_file_location("export_serving", REPO / "scripts" / "export_serving.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    parts = da.load_split("timestamp", da.CATEGORY)
    all_df = pd.concat(parts.values(), ignore_index=True)
    meta = da.load_meta(da.CATEGORY, items=set(all_df["itemId"]))
    meta["kind"] = [da.item_kind(c, t) for c, t in zip(meta["categories"], meta["title"])]
    systems = [da.item_system(c) for c in meta["categories"]]
    meta["system"], meta["system_older"] = [s if isinstance(s, str) else None for s, _ in systems], [o for _, o in systems]
    trending = ex.build_trending(all_df, meta.set_index("itemId")["kind"])
    details = item_info.read_details(da.meta_path(), set(all_df["itemId"]))
    stats = item_info.review_stats(all_df)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        cur.execute((REPO / "sql" / "schema.sql").read_text())          # adds new columns / tables if missing
        version = cur.execute("SELECT version FROM model_versions WHERE is_active").fetchone()[0]
        cur.execute("""CREATE TEMP TABLE upd (item_id TEXT, image_url TEXT, kind TEXT, system TEXT,
                                              system_older BOOLEAN) ON COMMIT DROP""")
        with cur.copy("COPY upd (item_id, image_url, kind, system, system_older) FROM STDIN") as cp:
            for row in meta.itertuples(index=False):
                cp.write_row((row.itemId, row.image_url, row.kind, row.system, bool(row.system_older)))
        cur.execute("""UPDATE items SET image_url = upd.image_url, kind = upd.kind, system = upd.system,
                              system_older = upd.system_older
                       FROM upd WHERE items.item_id = upd.item_id""")
        n = cur.rowcount
        cur.execute("DELETE FROM trending WHERE model_version = %s", (version,))
        ex.copy_rows(cur, "trending", ["model_version", "kind", "rank", "item_id"], trending.assign(model_version=version))
        ex.load_item_info(cur, details, stats)
        kinds = dict(cur.execute("SELECT kind, count(*) FROM items GROUP BY kind").fetchall())
        conn.commit()
    print(f"updated {n:,} items {kinds}; trending for {version}: "
          f"{trending.groupby('kind').size().to_dict()}; details for {len(details):,}, review stats for {len(stats):,}")


if __name__ == "__main__":
    main()
