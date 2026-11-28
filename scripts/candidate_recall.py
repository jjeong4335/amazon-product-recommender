"""How much of the valid answers each candidate strategy can reach (the ranker's ceiling).

    python scripts/candidate_recall.py            # timestamp split -> results/candidate_recall_timestamp.json

Candidate models use the best settings in results/eval_<split>.json and are
trained on train; recall is measured on valid (warm users and items only).
This is the analysis behind the switch from "RRF of ALS + ItemKNN cut to 100"
to "union of the top 100 from ALS, ItemKNN and RecentPopular".
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys import data_amazon as da  # noqa: E402
from recsys import ranker as rk  # noqa: E402
from recsys.env import run_info  # noqa: E402
from recsys.evaluate import relevant_items  # noqa: E402
from recsys.models import ALS, ItemKNN, RecentPopular  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="timestamp", choices=da.SPLITS)
    args = ap.parse_args()
    best = {n: m["best_params"] for n, m in
            json.loads((REPO / "results" / f"eval_{args.split}.json").read_text())["models"].items()}
    p = da.drop_cold(da.load_split(args.split, use_cache=False))
    rel, _ = relevant_items(p["valid"], p["train"])
    users = list(rel)
    models = {"als": ALS(**best["als"]), "item_knn": ItemKNN(**best["item_knn"]),
              "recent_popular": RecentPopular(**best["recent_popular"])}
    tops = {n: m.fit(p["train"]).recommend(users, k=100) for n, m in models.items()}

    def recall(fn):
        cands = {u: fn(u) for u in users}
        return {"recall": float(np.mean([len(rel[u] & set(cands[u])) / len(rel[u]) for u in users])),
                "avg_candidates": float(np.mean([len(c) for c in cands.values()]))}

    def union(u, srcs):
        return [i for i, _ in rk.rrf_merge([tops[s][u] for s in srcs], n=10**6)]

    strategies = {
        "als top 100": lambda u: tops["als"][u],
        "item_knn top 100": lambda u: tops["item_knn"][u],
        "recent_popular top 100": lambda u: tops["recent_popular"][u],
        "RRF(als, item_knn) cut to 100 (old ranker)": lambda u: union(u, ["als", "item_knn"])[:100],
        "RRF(als, item_knn, recent) cut to 100": lambda u: union(u, ["als", "item_knn", "recent_popular"])[:100],
        "union of top 100 from all three (new ranker)": lambda u: union(u, ["als", "item_knn", "recent_popular"]),
    }
    out = {"split": args.split, "part": "valid", "users": len(users), "candidate_models": best,
           "strategies": {}, "run": run_info(0)}
    for name, fn in strategies.items():
        out["strategies"][name] = recall(fn)
        print(f"{name:48s} {out['strategies'][name]}", flush=True)
    (REPO / "results" / f"candidate_recall_{args.split}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
