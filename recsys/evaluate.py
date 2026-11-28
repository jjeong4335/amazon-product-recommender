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
from recsys import ranker as rk
from recsys.models import ALS, ItemKNN, Popular, RecentPopular

K = 10
SEED = 0
N_BOOT = 1000
VALID_BOOT = 200   # CIs on valid are only informative; selection uses the mean
SELECT_BY = f"ndcg@{K}"
OUT = Path(__file__).resolve().parents[1] / "results"

GRIDS = {
    "popular": (Popular, {}),
    # window chosen on valid: 30/90/180/365/730 days gave NDCG@10 .0137/.0166/.0178/.0144/.0127
    "recent_popular": (RecentPopular, {"days": [90, 180, 365]}),
    "item_knn": (ItemKNN, {"neighbors": [50, 200, 400], "shrink": [10]}),
    # 8 settings: factors x reg, plus a higher confidence weight for the two larger models
    "als": (ALS, [{"factors": f, "reg": r, "alpha": 10} for f in (32, 64, 128) for r in (0.01, 0.1)]
                 + [{"factors": f, "reg": 0.1, "alpha": 40} for f in (64, 128)]),
}
RANKER_GRID = [{"num_leaves": 15, "min_child_samples": 50}, {"num_leaves": 63, "min_child_samples": 50}]
# comparisons reported with a paired bootstrap (model A minus model B on the same users)
# SASRec (PyTorch) settings; only run when torch is installed and the caller adds them (scripts/eval_sasrec.py)
SASREC_GRID = [{"dim": 64, "layers": 2, "max_len": 50}, {"dim": 128, "layers": 2, "max_len": 50}]
PAIRS = [("sasrec", "recent_popular"), ("sasrec", "als"), ("sasrec", "item_knn"),
         ("ranker_seq", "ranker"), ("ranker_seq", "recent_popular"), ("ranker_seq", "sasrec"),
         ("ranker", "recent_popular"), ("ranker", "als"), ("ranker", "item_knn"),
         ("recent_popular", "als"), ("als", "popular"), ("item_knn", "popular"), ("als", "item_knn")]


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


def grid(params):
    if isinstance(params, list):          # an explicit list of settings
        yield from params
        return
    keys = list(params)
    for values in itertools.product(*(params[k] for k in keys)):
        yield dict(zip(keys, values))


def run(parts: dict[str, pd.DataFrame], grids: dict = GRIDS, n_boot: int = N_BOOT, log=print,
        meta: pd.DataFrame | None = None, ranker_grid: list | None = RANKER_GRID,
        checkpoint=None) -> dict:
    cold = da.cold_start(parts)
    p = da.drop_cold(parts)
    train_valid = pd.concat([p["train"], p["valid"]], ignore_index=True)
    report = {"run": run_info(SEED), "k": K, "selection_metric": SELECT_BY, "n_boot": n_boot,
              "cold_start": cold, "models": {}, "paired": {}}
    per_user_test, best_params = {}, {}
    for name, (cls, params) in grids.items():
        tried = []
        for prm in grid(params) if params else [{}]:
            t0 = time.perf_counter()
            verbose = cls is ALS or getattr(cls, "name", "") == "sasrec"          # these print progress
            m = (cls(**prm, verbose=True) if verbose else cls(**prm)).fit(p["train"])
            fit_s = time.perf_counter() - t0
            v = score(m, p["train"], p["valid"], VALID_BOOT)["summary"]
            entry = {"params": prm, "valid": v, "fit_seconds": round(fit_s, 2)}
            if hasattr(m, "loss_parts"):          # ALS: objective parts at the last iteration
                entry["loss"] = m.loss_parts[-1]
            if hasattr(m, "history"):             # SASRec: loss and monitor NDCG per epoch, best epoch
                entry["epochs"], entry["best_epoch"] = m.history, m.best_epoch
            tried.append(entry)
            log(f"  {name:9s} {prm} valid {SELECT_BY}={v[SELECT_BY]['mean']:.4f} fit {fit_s:.1f}s")
        best = max(tried, key=lambda t: t["valid"][SELECT_BY]["mean"])
        final = cls(**best["params"]).fit(train_valid)         # same data range for every model
        test = score(final, train_valid, p["test"], n_boot)      # the only test evaluation
        per_user_test[name] = test["per_user"]
        report["models"][name] = {"best_params": best["params"], "grid": tried, "test": test["summary"]}
        best_params[name] = best["params"]
        log(f"{name:9s} best {best['params']} test {SELECT_BY}={test['summary'][SELECT_BY]['mean']:.4f}")
    if ranker_grid and {"als", "item_knn"} <= set(best_params):
        if checkpoint:
            checkpoint(report)                     # base models are saved even if the ranker fails
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            report["ranker_skipped"] = "lightgbm not installed"
            log("ranker skipped: lightgbm not installed")
        except OSError as e:                       # installed but its native library can't load (macOS: libomp)
            report["ranker_skipped"] = f"lightgbm could not load: {str(e).splitlines()[0][:160]}"
            log("ranker skipped: lightgbm is installed but could not load "
                "(on macOS: `brew install libomp` or `conda install -c conda-forge llvm-openmp`)")
        else:
            rep_r, pu = run_ranker(p, train_valid, best_params, meta, ranker_grid, n_boot, log)
            report["models"]["ranker"] = rep_r
            per_user_test["ranker"] = pu
            if "sasrec" in best_params:            # same ranker with SASRec as a fourth candidate source
                if checkpoint:
                    checkpoint(report)
                rep_s, pu_s = run_ranker(p, train_valid, best_params, meta, ranker_grid, n_boot, log, use_seq=True)
                report["models"]["ranker_seq"] = rep_s
                per_user_test["ranker_seq"] = pu_s
    for a, b in PAIRS:
        if a in per_user_test and b in per_user_test:
            report["paired"][f"{a} - {b}"] = {
                metric: paired_bootstrap(per_user_test[a][metric], per_user_test[b][metric], n_boot, SEED)
                for metric in per_user_test[a]}
    return report


def _sasrec(params):
    from recsys.models.sasrec import SASRec
    return SASRec(**params, verbose=True)


def run_ranker(p, train_valid, best_params, meta, ranker_grid, n_boot, log, use_seq=False):
    """Two-stage model: see recsys/ranker.py for the protocol. use_seq adds SASRec as a fourth source."""
    tag = "ranker_seq" if use_seq else "ranker"
    # stage 1 on train; labels from valid, split into A (fit) and B (early stopping, settings)
    log(f"{tag} 1/4: refitting ALS + ItemKNN + RecentPopular{' + SASRec' if use_seq else ''} on train")
    als = ALS(**best_params["als"]).fit(p["train"])
    knn = ItemKNN(**best_params["item_knn"]).fit(p["train"])
    rp_params = best_params.get("recent_popular", {"days": 180})
    rp = RecentPopular(**rp_params).fit(p["train"])
    rel_valid, _ = relevant_items(p["valid"], p["train"])
    users_a, users_b = split_users_checked(rel_valid)
    # cap the ranker's training/selection users (a random subset, seed fixed): last_out has
    # 94,600 valid users and ~263 candidates each; 20,000 per half is plenty to fit LightGBM.
    # Test is never capped: every test user is scored.
    users_a, users_b = cap_users(users_a), cap_users(users_b)
    seq = _sasrec(best_params["sasrec"]).fit(p["train"]) if use_seq else None
    feats = rk.CandidateFeatures(als, knn, p["train"], meta, recent=rp, seq=seq)
    log(f"{tag} 2/4: building candidates + features for {len(users_a):,} + {len(users_b):,} valid users")
    cand_a = rk.label(feats.build(users_a), rel_valid)
    cand_b = rk.label(feats.build(users_b), rel_valid)
    train_a, dropped_a = rk.training_groups(cand_a)
    stop_b, dropped_b = rk.training_groups(cand_b)
    rel_b = {u: rel_valid[u] for u in users_b}
    tried = []
    log(f"{tag} 3/4: training LightGBM on {train_a['userId'].nunique():,} users with a positive candidate")
    for prm in ranker_grid:
        model = rk.fit_ranker(train_a, stop_b, prm, SEED)
        recs_b = rk.rank_with(model, cand_b, K)              # all B users, not only those with positives
        v = float(np.mean(list(per_user(recs_b, rel_b, K)[SELECT_BY].values())))
        tried.append({"params": prm, "valid_b": {SELECT_BY: v}, "best_iteration": int(model.best_iteration_ or 0),
                      "model": model})
        log(f"  {tag:10s}{prm} valid-B {SELECT_BY}={v:.4f} trees {model.best_iteration_}")
    best = max(tried, key=lambda t: t["valid_b"][SELECT_BY])

    # test: stage 1 refit on train + valid, candidates and features rebuilt, scored once
    log(f"{tag} 4/4: refitting the candidate models on train + valid, scoring test once")
    als_t = ALS(**best_params["als"]).fit(train_valid)
    knn_t = ItemKNN(**best_params["item_knn"]).fit(train_valid)
    rp_t = RecentPopular(**rp_params).fit(train_valid)
    rel_test, emptied = relevant_items(p["test"], train_valid)
    seq_t = _sasrec(best_params["sasrec"]).fit(train_valid) if use_seq else None
    cand_t = rk.CandidateFeatures(als_t, knn_t, train_valid, meta, recent=rp_t, seq=seq_t).build(list(rel_test))
    t0 = time.perf_counter()
    recs = rk.rank_with(best["model"], cand_t, K)
    ms = (time.perf_counter() - t0) / max(len(rel_test), 1) * 1000
    pu = per_user(recs, rel_test, K)
    summary = {}
    for metric, by_user in pu.items():
        vals = np.array(list(by_user.values()))
        summary[metric] = {"mean": float(vals.mean()), "ci95": list(bootstrap_ci(vals, n_boot, SEED))}
    summary.update({"coverage": coverage(recs, rel_test, K, len(als_t.item_ids)), "ms_per_user": ms,
                    "users": len(rel_test), "users_with_only_repeats": emptied})
    importance = dict(zip(rk.feature_cols(cand_t), (int(x) for x in best["model"].feature_importances_)))
    log(f"{tag}    best {best['params']} test {SELECT_BY}={summary[SELECT_BY]['mean']:.4f}")
    return {"best_params": best["params"], "candidate_models": best_params,
            "grid": [{k: v for k, v in t.items() if k != "model"} for t in tried],
            "candidates": {"sources": ["als", "item_knn", "recent_popular"] + (["sasrec"] if use_seq else []),
                           "per_source": rk.PER_SOURCE,
                           "avg_per_user": float(cand_t.groupby("userId").size().mean()) if len(cand_t) else 0.0,
                           "recall_valid": rk.candidate_recall(pd.concat([cand_a, cand_b]), rel_valid),
                           "recall_test": rk.candidate_recall(cand_t, rel_test)},
            "training_groups": {"users_A": len(users_a), "users_B": len(users_b),
                                "cap_per_half": MAX_RANKER_USERS,
                                "A_dropped_no_positive": dropped_a, "B_dropped_no_positive": dropped_b},
            "feature_importance_splits": importance,
            "test": summary}, pu


MAX_RANKER_USERS = 20_000


def cap_users(users: list, n: int | None = None) -> list:
    n = MAX_RANKER_USERS if n is None else n
    if len(users) <= n:
        return users
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(np.array(users, dtype=object), size=n, replace=False).tolist())


def split_users_checked(rel_valid: dict) -> tuple[list, list]:
    a, b = rk.split_users(rel_valid, SEED)
    assert not set(a) & set(b)
    return a, b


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
        r = rep["models"].get("ranker")
        if r:
            c, tg = r["candidates"], r["training_groups"]
            if "per_source" in c:      # current candidate design
                cand = (f"union of the top {c['per_source']} from {', '.join(c['sources'])} "
                        f"({c['avg_per_user']:.0f} items per user on average); candidate recall = {c['recall_test']:.4f}")
            else:                       # results saved by the first ranker version
                cand = (f"RRF (k={c['rrf_k']}) of ALS + ItemKNN cut to {c['n']} (first ranker version); "
                        f"candidate recall = {c['recall@100_test']:.4f}")
            lines += ["", f"Ranker candidates: {cand} on test (the ceiling for the ranker). "
                      f"Training users A/B = {tg['users_A']:,}/{tg['users_B']:,}; dropped from training for having no "
                      f"positive candidate: {tg['A_dropped_no_positive']:,}/{tg['B_dropped_no_positive']:,} "
                      "(still scored in every evaluation)."]
        elif rep.get("ranker_skipped"):
            lines += ["", f"Ranker: not run ({rep['ranker_skipped']})."]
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


def write_als_tuning(rep: dict, split: str):
    """ALS settings vs objective parts and validation metrics: the overfitting check.
    Writes results/als_tuning_<split>.json and .png (x = factors, one line per reg/alpha)."""
    rows = [{**g["params"], **g.get("loss", {}),
             f"valid_{SELECT_BY}": g["valid"][SELECT_BY]["mean"],
             f"valid_recall@{K}": g["valid"][f"recall@{K}"]["mean"], "fit_seconds": g["fit_seconds"]}
            for g in rep["models"].get("als", {}).get("grid", [])]
    if not rows:
        return
    (OUT / f"als_tuning_{split}.json").write_text(json.dumps(rows, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for (reg, alpha), g in df.groupby(["reg", "alpha"]):
        g = g.sort_values("factors")
        lab = f"reg={reg}, alpha={alpha}"
        axes[0].plot(g["factors"], g["reconstruction"], marker="o", label=lab)
        axes[1].plot(g["factors"], g[f"valid_{SELECT_BY}"], marker="o", label=lab)
        axes[2].plot(g["factors"], g[f"valid_recall@{K}"], marker="o", label=lab)
    for ax, t in zip(axes, ["train reconstruction loss", f"valid NDCG@{K}", f"valid Recall@{K}"]):
        ax.set_title(t)
        ax.set_xlabel("factors")
        ax.set_xscale("log", base=2)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"ALS settings ({split} split): lower train loss with flat or falling valid metrics = overfitting (loss only comparable within the same reg and alpha)")
    fig.tight_layout()
    fig.savefig(OUT / f"als_tuning_{split}.png", dpi=120)
    plt.close(fig)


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
        parts = da.load_split(args.split, args.category)
        meta = da.load_meta(args.category) if da.meta_path(args.category).exists() else None
        out_json = OUT / f"eval_{args.split}.json"

        def save(rep):
            rep["split"], rep["category"] = args.split, args.category
            out_json.write_text(json.dumps(rep, indent=2, default=str))

        rep = run(parts, meta=meta, checkpoint=save)
        write_als_tuning(rep, args.split)
        save(rep)
    write_markdown()
    print(f"Wrote {OUT / 'results.md'}")


if __name__ == "__main__":
    main()
