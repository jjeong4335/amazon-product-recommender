"""Embed every item title into item_embeddings (pgvector).

Runs inside the API container, which already has the model:
    docker compose run --rm -v "$PWD/scripts:/app/scripts" api python scripts/embed_items.py

Reads titles from the items table (loaded by export_serving.py), so it needs no
dataset files. Items with an empty title get no embedding. Replaces all rows
in one transaction.
"""
import argparse
import io
import os
import sys
import time
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serving.embedding import MODEL, FastEmbedder, to_pgvector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    emb = FastEmbedder()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute((Path(__file__).resolve().parents[1] / "sql" / "schema.sql").read_text())
        rows = conn.execute("SELECT item_id, title FROM items WHERE title <> '' ORDER BY item_id").fetchall()
        t0 = time.time()
        vecs = emb.embed([t for _, t in rows], batch_size=args.batch)
        secs = time.time() - t0
        buf = io.StringIO()
        for (item_id, _), v in zip(rows, vecs):
            buf.write(f"{item_id}\t{MODEL}\t{to_pgvector(v)}\n")
        buf.seek(0)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM item_embeddings")
            with cur.copy("COPY item_embeddings (item_id, model, embedding) FROM STDIN") as cp:
                cp.write(buf.read())
        conn.commit()
    print(f"embedded {len(rows):,} titles with {MODEL} in {secs:.1f} s ({len(rows) / secs:.0f} titles/s)")


if __name__ == "__main__":
    main()
