"""Compare every model on the same time split.

1. Tune each model's settings on the validation slice (trained on train only).
2. Retrain the chosen settings on train + validation and score once on test.
The test slice is touched exactly once per model, so the test numbers aren't tuned.

Run:  python -m recsys.evaluate            (writes results/results.md and .json)
      python -m recsys.evaluate --quick    (smaller grid)
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import pandas as pd

from recsys import data
from recsys.metrics import evaluate
from recsys.models import ALS, GenrePopular, ItemKNN, Popular
from recsys.split import relevant_items, time_split

K = 10
OUT = Path(__file__).resolve().parents[1] / "results"

GRIDS = {
    "popular": (Popular, {}),
    "genre_popular": (GenrePopular, {}),
    "item_knn": (ItemKNN, {"neighbors": [20, 50, 100, 200], "shrink": [0, 10, 50]}),
    "als": (ALS, {"factors": [32, 64, 128], "reg": [0.01, 0.1, 1.0], "alpha": [1, 10, 40]}),
}
QUICK = {"item_knn": {"neighbors": [50, 200], "shrink": [10]},
         "als": {"factors": [32, 64], "reg": [0.1], "alpha": [10, 40]}}


def grid(params: dict):
    keys = list(params)
    for values in itertools.product(*(params[k] for k in keys)):
        yield dict(zip(keys, values))


def score(model, history, part, n_items):
    rel = relevant_items(part, history)
    t0 = time.perf_counter()
    recs = model.recommend(list(rel), k=K)
    ms_per_user = (time.perf_counter() - t0) / max(len(rel), 1) * 1000
    m = evaluate(recs, rel, K, n_items)
    m["ms_per_user"] = ms_per_user
    return m


def run(ratings: pd.DataFrame, movies: pd.DataFrame, quick: bool = False, metric: str = f"ndcg@{K}") -> dict:
    s = time_split(ratings)
    train_val = pd.concat([s.train, s.val])
    report = {"split": {
        "train_ratings": len(s.train), "val_ratings": len(s.val), "test_ratings": len(s.test),
        "val_cutoff": str(s.val_cutoff), "test_cutoff": str(s.test_cutoff),
        "cold_users_val": s.cold_users_val, "cold_users_test": s.cold_users_test,
        "k": K, "selection_metric": metric}, "models": {}}

    for name, (cls, params) in GRIDS.items():
        params = QUICK.get(name, params) if quick else params
        tried = []
        for p in grid(params) if params else [{}]:
            t0 = time.perf_counter()
            model = cls(**p).fit(s.train, movies)
            fit_s = time.perf_counter() - t0
            m = score(model, s.train, s.val, len(model.item_ids))
            tried.append({"params": p, "val": m, "fit_seconds": fit_s})
            print(f"  {name:14s} {p}  val {metric}={m[metric]:.4f}  fit {fit_s:.1f}s")
        best = max(tried, key=lambda t: t["val"][metric])
        final = cls(**best["params"]).fit(train_val, movies)
        test = score(final, train_val, s.test, len(final.item_ids))
        report["models"][name] = {"best_params": best["params"], "val": best["val"],
                                  "test": test, "grid_size": len(tried)}
        print(f"{name:14s} best {best['params']}  test {metric}={test[metric]:.4f}")
    return report


def to_markdown(rep: dict) -> str:
    sp = rep["split"]
    k = sp["k"]
    cols = [f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"hit_rate@{k}", "coverage"]
    lines = [
        "# Results (test slice, touched once per model)", "",
        f"Time split: train < {sp['val_cutoff'][:10]} ≤ validation < {sp['test_cutoff'][:10]} ≤ test. "
        f"{sp['train_ratings']:,} / {sp['val_ratings']:,} / {sp['test_ratings']:,} ratings "
        f"(warm users only; {sp['cold_users_test']} cold-start test users not scored). "
        f"Relevant = rated ≥ 4.0 and not seen before. Settings chosen on validation by {sp['selection_metric']}.", "",
        "| Model | " + " | ".join(cols) + " | users | ms/user | settings |",
        "|---|" + "---|" * (len(cols) + 3),
    ]
    for name, m in rep["models"].items():
        t = m["test"]
        lines.append(f"| {name} | " + " | ".join(f"{t[c]:.4f}" for c in cols)
                     + f" | {t['users']} | {t['ms_per_user']:.2f} | {m['best_params'] or '-'} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    ratings, movies = data.load()
    rep = run(ratings, movies, quick=args.quick)
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(rep, indent=2))
    (OUT / "results.md").write_text(to_markdown(rep))
    print(f"\nWrote {OUT / 'results.md'}")


if __name__ == "__main__":
    main()
