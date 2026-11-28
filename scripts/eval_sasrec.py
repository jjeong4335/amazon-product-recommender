"""Does a deep sequential model beat the recency baseline? SASRec (PyTorch) in the same evaluation.

    pip install -r requirements-dl.txt
    python scripts/eval_sasrec.py --split timestamp       # -> results/eval_timestamp_sasrec.json, results/sasrec.md
    python scripts/eval_sasrec.py --smoke                 # 2 epochs on 3,000 users: checks the install, in minutes

Same protocol as recsys/evaluate.py: settings chosen on valid, refit on train + valid,
test scored once, cold-start users and items excluded, paired bootstrap on the same users.
To keep the run short, the existing models are not grid-searched again: each uses the
setting results/eval_<split>.json chose. Only SASRec's settings are searched. The run fits:
  recent_popular, item_knn, als     one setting each (from the earlier search)
  sasrec                            evaluate.SASREC_GRID, epochs by early stopping inside train
  ranker                            LightGBM over ALS + ItemKNN + RecentPopular candidates (as before)
  ranker_seq                        the same ranker with SASRec as a fourth candidate source
"""
import argparse
import json
import os
import sys
from pathlib import Path

# macOS: PyTorch and LightGBM each ship an OpenMP runtime; loading torch first and then
# training LightGBM segfaults. Load LightGBM's first and allow the duplicate runtime.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import lightgbm  # noqa: F401,E402
except (ImportError, OSError):
    pass

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys import data_amazon as da  # noqa: E402
from recsys import evaluate as ev  # noqa: E402
from recsys.models import ALS, ItemKNN, RecentPopular  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="timestamp", choices=da.SPLITS)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the install")
    ap.add_argument("--device", default=None, help="torch device, default cpu (e.g. mps on Apple silicon)")
    args = ap.parse_args()
    from recsys.models.sasrec import SASRec        # fails fast here if torch is missing

    prev = json.loads((REPO / "results" / f"eval_{args.split}.json").read_text())["models"]
    fixed = lambda name: [prev[name]["best_params"]]  # noqa: E731
    sas_grid = [{**g, "device": args.device} for g in ev.SASREC_GRID]
    parts = da.load_split(args.split, da.CATEGORY)
    meta = da.load_meta(da.CATEGORY) if da.meta_path(da.CATEGORY).exists() else None
    if args.smoke:
        import numpy as np
        users = set(np.random.default_rng(0).choice(parts["train"]["userId"].unique(), 3000, replace=False))
        parts = {k: v[v["userId"].isin(users)] for k, v in parts.items()}
        sas_grid = [{**sas_grid[0], "max_epochs": 2, "monitor_users": 200}]
    grids = {"recent_popular": (RecentPopular, fixed("recent_popular")),
             "item_knn": (ItemKNN, fixed("item_knn")),
             "als": (ALS, fixed("als")),
             "sasrec": (SASRec, sas_grid)}
    out = REPO / "results" / (f"eval_{args.split}_sasrec" + ("_smoke" if args.smoke else "") + ".json")

    def save(rep):
        rep["split"], rep["note"] = args.split, "non-SASRec settings reused from results/eval_<split>.json"
        out.write_text(json.dumps(rep, indent=2, default=str))

    rep = ev.run(parts, grids=grids, meta=meta, checkpoint=save,
                 ranker_grid=ev.RANKER_GRID[:1] if args.smoke else ev.RANKER_GRID)
    save(rep)
    md = summary_markdown(rep)
    if not args.smoke:
        (REPO / "results" / "sasrec.md").write_text(md)
    print(md)


def summary_markdown(rep: dict) -> str:
    m, k = rep["models"], f"ndcg@{rep['k']}"
    lines = ["# SASRec (PyTorch) against the existing models", "",
             f"Split: {rep['split']}. Test {k}, mean [95% user-bootstrap CI]. Settings chosen on valid.", "",
             "| model | NDCG@10 | Recall@10 | coverage |", "|---|---|---|---|"]
    for name, r in sorted(m.items(), key=lambda x: -x[1]["test"][k]["mean"]):
        t = r["test"]
        lines.append(f"| {name} | {t[k]['mean']:.4f} [{t[k]['ci95'][0]:.4f}, {t[k]['ci95'][1]:.4f}] "
                     f"| {t['recall@10']['mean']:.4f} | {t['coverage']:.2%} |")
    lines += ["", "Paired differences (same users):", "", "| comparison | ΔNDCG@10 |", "|---|---|"]
    for pair, d in rep["paired"].items():
        x = d[k]
        lines.append(f"| {pair} | {x['mean_diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"
                     f"{'' if x['significant'] else ' (n.s.)'} |")
    if "sasrec" in m:
        g = m["sasrec"]
        lines += ["", f"SASRec best setting: {g['best_params']}."]
        for t in g["grid"]:
            lines.append(f"- {t['params']}: valid {k} {t['valid'][k]['mean']:.4f}, best epoch {t.get('best_epoch')}, "
                         f"fit {t['fit_seconds']:.0f} s")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
