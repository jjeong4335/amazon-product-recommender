"""Evaluate every model on an official Amazon Reviews 2023 split.

    python -m recsys.evaluate --split timestamp        # main (no future leakage)
    python -m recsys.evaluate --split last_out         # for comparison with papers
    python -m recsys.evaluate --report                 # rebuild results/results.md only

Protocol, per split:
  1. drop valid/test rows whose user or item never appears in the history
     (cold start; counts are saved)
  2. tune each model on valid (trained on train)
  3. retrain the chosen settings on train + valid and score test ONCE
Relevant = every item the user interacted with (reviewed) in the evaluation
part that they hadn't already interacted with in the history.
Writes results/eval_<split>.json and results/results.md.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recsys import data_amazon as da
from recsys.env import run_info
from recsys.metrics import bootstrap_ci, coverage, paired_bootstrap, per_user
from recsys.models import ALS, ItemKNN, Popular

K = 10
SEED = 0
N_BOOT = 1000
VALID_BOOT = 200   # CIs on valid are only informative; selection uses the mean
SELECT_BY = f"ndcg@{K}"
OUT = Path(__file__).resolve().parents[1] / "results"

GRIDS = {
    "popular": (Popular, {}),
    "item_knn": (ItemKNN, {"neighbors": [50, 200], "shrink": [10]}),
    "als": (ALS, {"factors": [32, 64], "reg": [0.1], "alpha": [10]}),   # full grid: stage 3
}
# comparisons reported with a paired bootstrap (model A minus model B on the same users)
PAIRS = [("als", "popular"), ("item_knn", "popular"), ("als", "item_knn")]


def relevant_items(part: pd.DataFrame, history: pd.DataFrame) -> tuple[dict, int]:
    """{user: items in part not already in their history}; also how many users had
    nothing left (every evaluation item was a repeat)."""
    seen = history.groupby("userId")["itemId"].agg(set).to_dict()
    rel, emptied = {}, 0
    for u, items in part.groupby("userId")["itemId"].agg(set).items():
        items = items - seen.get(u, set())
        if items:
            rel[u] = items
        else:
            emptied += 1
    return rel, emptied


def score(model, history: pd.DataFrame, part: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    rel, emptied = relevant_items(part, history)
    t0 = time.perf_counter()
    recs = model.recommend(list(rel), k=K)
    ms_per_user = (time.perf_counter() - t0) / max(len(rel), 1) * 1000
    pu = per_user(recs, rel, K)
    summary = {}
    for metric, by_user in pu.items():
        v = np.array(list(by_user.values()))
        summary[metric] = {"mean": float(v.mean()) if len(v) else float("nan"),
                           "ci95": list(bootstrap_ci(v, n_boot, SEED))}
    summary["coverage"] = coverage(recs, rel, K, len(model.item_ids))
    summary["ms_per_user"] = ms_per_user
    summary["users"] = len(rel)
    summary["users_with_only_repeats"] = emptied
    return {"summary": summary, "per_user": pu}


def grid(params: dict):
    keys = list(params)
    for values in itertools.product(*(params[k] for k in keys)):
        yield dict(zip(keys, values))


def run(parts: dict[str, pd.DataFrame], grids: dict = GRIDS, n_boot: int = N_BOOT, log=print) -> dict:
    cold = da.cold_start(parts)
    p = da.drop_cold(parts)
    train_valid = pd.concat([p["train"], p["valid"]], ignore_index=True)
    report = {"run": run_info(SEED), "k": K, "selection_metric": SELECT_BY, "n_boot": n_boot,
              "cold_start": cold, "models": {}, "paired": {}}
    per_user_test = {}
    for name, (cls, params) in grids.items():
        tried = []
        for prm in grid(params) if params else [{}]:
            t0 = time.perf_counter()
            m = cls(**prm).fit(p["train"])
            fit_s = time.perf_counter() - t0
            v = score(m, p["train"], p["valid"], VALID_BOOT)["summary"]
            tried.append({"params": prm, "valid": v, "fit_seconds": round(fit_s, 2)})
            log(f"  {name:9s} {prm} valid {SELECT_BY}={v[SELECT_BY]['mean']:.4f} fit {fit_s:.1f}s")
        best = max(tried, key=lambda t: t["valid"][SELECT_BY]["mean"])
        final = cls(**best["params"]).fit(train_valid)         # same data range for every model
        test = score(final, train_valid, p["test"], n_boot)      # the only test evaluation
        per_user_test[name] = test["per_user"]
        report["models"][name] = {"best_params": best["params"], "grid": tried, "test": test["summary"]}
        log(f"{name:9s} best {best['params']} test {SELECT_BY}={test['summary'][SELECT_BY]['mean']:.4f}")
    for a, b in PAIRS:
        if a in per_user_test and b in per_user_test:
            report["paired"][f"{a} - {b}"] = {
                metric: paired_bootstrap(per_user_test[a][metric], per_user_test[b][metric], n_boot, SEED)
                for metric in per_user_test[a]}
    return report


def _fmt(cell: dict) -> str:
    lo, hi = cell["ci95"]
    return f"{cell['mean']:.4f} [{lo:.4f}, {hi:.4f}]"


def results_markdown(reports: dict[str, dict | None]) -> str:
    lines = ["# Results", "",
             "Test part of each official split, scored once per model after tuning on valid. "
             f"Mean [95% bootstrap CI over users]. K = {K}. Interactions are reviews.", ""]
    for split in da.SPLITS:
        rep = reports.get(split)
        lines += [f"## {split}" + (" (main)" if split == "timestamp" else " (comparison with papers)"), ""]
        if not rep:
            lines += ["TBD: not run yet (`python -m recsys.evaluate --split " + split + "`).", ""]
            continue
        cs = rep["cold_start"]["test"]
        lines += [f"Run {rep['run']['run_at_utc']} on {rep['run']['cpu_count']} CPUs / {rep['run']['ram_gb']} GB. "
                  f"Cold start excluded from test: {cs['new_users']:,} new users, {cs['new_items']:,} new items, "
                  f"{cs['excluded_interactions']:,} rows ({cs['excluded_share']:.1%}). "
                  f"Users evaluated: {cs['eval_users']:,}.", "",
                  "| model | Recall@10 | NDCG@10 | coverage | ms/user | settings |", "|---|---|---|---|---|---|"]
        for name, m in rep["models"].items():
            t = m["test"]
            lines.append(f"| {name} | {_fmt(t[f'recall@{K}'])} | {_fmt(t[f'ndcg@{K}'])} | "
                         f"{t['coverage']:.4f} | {t['ms_per_user']:.2f} | {m['best_params'] or '-'} |")
        if rep["paired"]:
            lines += ["", "Paired differences (same users):", "",
                      "| comparison | ΔRecall@10 | ΔNDCG@10 |", "|---|---|---|"]
            for pair, d in rep["paired"].items():
                cells = []
                for metric in (f"recall@{K}", f"ndcg@{K}"):
                    x = d[metric]
                    star = "" if x["significant"] else " (n.s.)"
                    cells.append(f"{x['mean_diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]{star}")
                lines.append(f"| {pair} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def write_markdown():
    reports = {}
    for split in da.SPLITS:
        f = OUT / f"eval_{split}.json"
        reports[split] = json.loads(f.read_text()) if f.exists() else None
    (OUT / "results.md").write_text(results_markdown(reports))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="timestamp", choices=da.SPLITS)
    ap.add_argument("--category", default=da.CATEGORY)
    ap.add_argument("--report", action="store_true", help="only rebuild results.md from saved JSON")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.report:
        rep = run(da.load_split(args.split, args.category))
        rep["split"], rep["category"] = args.split, args.category
        (OUT / f"eval_{args.split}.json").write_text(json.dumps(rep, indent=2, default=str))
    write_markdown()
    print(f"Wrote {OUT / 'results.md'}")


if __name__ == "__main__":
    main()
