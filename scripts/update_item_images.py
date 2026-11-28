"""Fill items.image_url in an already-loaded serving database from the metadata file,
without re-running export_serving.py.

    DATABASE_URL=postgresql://recsys:recsys@localhost:5432/recsys python scripts/update_item_images.py
"""
import os
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recsys import data_amazon as da  # noqa: E402


def main():
    meta = da.load_meta()[["itemId", "image_url"]].dropna()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        cur.execute("ALTER TABLE items ADD COLUMN IF NOT EXISTS image_url TEXT")
        cur.execute("CREATE TEMP TABLE img (item_id TEXT, image_url TEXT) ON COMMIT DROP")
        with cur.copy("COPY img (item_id, image_url) FROM STDIN") as cp:
            for row in meta.itertuples(index=False):
                cp.write_row((row.itemId, row.image_url))
        cur.execute("UPDATE items SET image_url = img.image_url FROM img WHERE items.item_id = img.item_id")
        n = cur.rowcount
        total = cur.execute("SELECT count(*) FROM items").fetchone()[0]
        conn.commit()
    print(f"image_url set for {n:,} of {total:,} items")


if __name__ == "__main__":
    main()
