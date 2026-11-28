"""Search quality: keyword vs semantic vs hybrid, through the served code path.

    docker compose run --rm -v "$PWD/scripts:/app/scripts" -v "$PWD/data:/app/data" \
        -v "$PWD/results:/app/results" api python scripts/search_eval.py

Needs the items table (export_serving.py), item_embeddings (embed_items.py) and
the item metadata file (data/raw/meta/meta_Video_Games.jsonl). Both search
indexes see only the item titles; the queries come from other fields.

Query sets, built deterministically (seed 0) from the metadata:
  describe  "I know what it is, not what it's called": the first 12 words of the
            item's description with every word of its title removed. The one
            relevant item is the item itself. Metrics: MRR@10, hit@10.
  category  "show me a kind of product": "<platform> <leaf category>" for every
            category path with at least 30 items, e.g. "pc gaming keyboards".
            Relevant = items with exactly that path. Metric: precision@10.
Means come with a query-level bootstrap 95% interval, and differences between
methods with a paired bootstrap on the same queries.
Also reported: queries with no result, ms per query, and how many of the exact
nearest neighbours the HNSW index returns (ANN recall@10).
"""
import json
import os
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from serving.embedding import MODEL, FastEmbedder  # noqa: E402
from serving.repository import PostgresRepository  # noqa: E402
from serving.service import Service  # noqa: E402

K, SEED, N_DESCRIBE, QUERY_WORDS, MIN_CATEGORY, N_BOOT = 10, 0, 1000, 12, 30, 1000
PAIRS = (("semantic", "keyword"), ("semantic", "keyword_any"), ("hybrid", "semantic"))
META = REPO / "data" / "raw" / "meta" / "meta_Video_Games.jsonl"
WORD = re.compile(r"[a-z0-9]+")
METHODS = ("keyword", "keyword_any", "semantic", "hybrid")   # keyword_any: offline only, any word may match


def text(x) -> str:
    if x is None:
        return ""
    return x if isinstance(x, str) else " ".join(map(str, x))


def build_queries(meta_rows: list[dict], known: set[str]) -> dict:
    rows = sorted((r for r in meta_rows if r["parent_asin"] in known), key=lambda r: r["parent_asin"])
    describe = []
    for r in rows:
        title_words = set(WORD.findall(text(r.get("title")).lower()))
        words = [w for w in WORD.findall(text(r.get("description")).lower()) if w not in title_words]
        if title_words and len(words) >= QUERY_WORDS:
            describe.append({"query": " ".join(words[:QUERY_WORDS]), "relevant": [r["parent_asin"]]})
    describe = random.Random(SEED).sample(describe, min(N_DESCRIBE, len(describe)))
    by_path = defaultdict(list)
    for r in rows:
        path = tuple(r.get("categories") or ())
        if len(path) >= 3:
            by_path[path].append(r["parent_asin"])
    category, seen = [], set()
    for path, items in sorted(by_path.items()):
        if len(items) < MIN_CATEGORY:
            continue
        platform = path[-3] if path[-2] == "Accessories" else path[-2]
        q = f"{platform} {path[-1]}".lower()
        if q not in seen:
            seen.add(q)
            category.append({"query": q, "relevant": items, "path": " > ".join(path)})
    return {"describe": describe, "category": category}


def score(kind: str, got: list[str], relevant: list[str]) -> float:
    if kind == "category":
        rel = set(relevant)
        return sum(i in rel for i in got[:K]) / K
    for r, i in enumerate(got[:K], 1):            # reciprocal rank of the one relevant item
        if i == relevant[0]:
            return 1.0 / r
    return 0.0


def ci95(vals, seed=SEED):
    """Query-level bootstrap: 95% interval of the mean."""
    import numpy as np
    v = np.asarray(vals, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(N_BOOT, len(v)))
    return [float(x) for x in np.percentile(v[idx].mean(axis=1), [2.5, 97.5])]


def paired(a, b):
    """Same queries, two methods: mean difference and its bootstrap interval."""
    d = [x - y for x, y in zip(a, b)]
    lo, hi = ci95(d)
    return {"mean_diff": statistics.fmean(d), "ci95": [lo, hi], "significant": lo > 0 or hi < 0}


def run(svc: Service, repo: PostgresRepository, queries: dict) -> dict:
    out = {}
    for kind, qs in queries.items():
        res, per = {"queries": len(qs)}, {}
        vecs = svc.embedder.embed([q["query"] for q in qs])
        for mode in METHODS:
            vals, empty, ms = [], 0, []
            for q in qs:
                t0 = time.perf_counter()
                hits = (repo.search(q["query"], K, any_term=True) if mode == "keyword_any"
                        else svc.search(q["query"], K, mode)["items"])
                got = [x["item_id"] for x in hits]
                ms.append((time.perf_counter() - t0) * 1000)
                empty += not got
                vals.append(score(kind, got, q["relevant"]))
            per[mode] = vals
            m = {"mean": statistics.fmean(vals), "ci95": ci95(vals), "no_result": empty,
                 "ms_p50": statistics.median(ms)}
            if kind == "describe":
                hits = [float(v > 0) for v in vals]
                m["hit@10"], m["hit@10_ci95"] = statistics.fmean(hits), ci95(hits)
            res[mode] = m
        res["paired"] = {f"{a} - {b}": paired(per[a], per[b]) for a, b in PAIRS}
        overlap = []                                  # HNSW vs exact search, same vectors
        for v in vecs:
            ann = {x["item_id"] for x in repo.semantic_search(v, K)}
            exact = {x["item_id"] for x in repo.semantic_search(v, K, exact=True)}
            overlap.append(len(ann & exact) / K)
        res["ann_recall@10"] = statistics.fmean(overlap)
        out[kind] = res
    return out


def main():
    repo = PostgresRepository(os.environ["DATABASE_URL"])
    svc = Service(repo, embedder=FastEmbedder())
    known = {r["item_id"] for r in repo._all("SELECT item_id FROM item_embeddings", ())}
    with open(META, encoding="utf-8") as f:
        meta = [json.loads(line) for line in f]
    queries = build_queries(meta, known)
    svc.search("warm up", K, "hybrid")                # load the model before timing
    r = {"model": MODEL, "indexed_text": "item title only (both indexes)", "k": K, "seed": SEED,
         "items_indexed": len(known), "results": run(svc, repo, queries),
         "examples": {kind: [q["query"] for q in qs[:5]] for kind, qs in queries.items()}}
    (REPO / "results" / "search_eval.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r["results"], indent=2))


if __name__ == "__main__":
    main()
