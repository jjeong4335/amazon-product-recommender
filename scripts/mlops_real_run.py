"""One full run of the MLOps lifecycle on the real Amazon Reviews 2023 data (Video_Games,
official `timestamp` split), recorded to results/mlops_real_run.json and .md.

    bash scripts/download_data.sh            # or: python scripts/mlops_real_run.py --download
    python scripts/mlops_real_run.py --users 20000

Steps, all against one fresh MLflow store in runs/mlops_real/ (git-ignored):
  1. v1  SASRec (default config, seed 0)            -> registered, compared, promoted (no champion yet)
  2. routine retrains: same config, seeds 1..--retrain-attempts, each compared with the champion on
     the same validation users; stops at the first promotion (a failed retrain is retried, as in ops)
  3. gate check: 1 epoch at lr 1e-5                 -> compared with the champion; expected to be rejected
  4. rollback drill: champion -> previous (the champion a retrain replaced), if one was promoted
  5. monitor: drift and quality of the champion on the test period
Every comparison scores champion and challenger on the same sampled validation users
(fixed seed), through the registered pyfunc artifacts.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "runs" / "mlops_real"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=20000, help="training users to sample (0 = all)")
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--eval-users", type=int, default=5000)
    ap.add_argument("--download", action="store_true", help="run scripts/download_data.sh first")
    ap.add_argument("--retrain-attempts", type=int, default=3)
    ap.add_argument("--tag", default="", help="suffix for the results files, e.g. all_users")
    a = ap.parse_args()

    store = STORE.parent / ("mlops_real" + (f"_{a.tag}" if a.tag else ""))
    if a.download:
        subprocess.run(["bash", str(ROOT / "scripts" / "download_data.sh")], check=True,
                       env={**os.environ, "SKIP_META": "1"})
    store.mkdir(parents=True, exist_ok=True)
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{store / 'mlruns.db'}"
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.chdir(store)                                  # local artifacts live next to the store
    sys.path.insert(0, str(ROOT))

    import mlflow
    import pandas as pd

    from recsys.mlops import config as C
    from recsys.mlops import data as D
    from recsys.mlops import registry
    from recsys.mlops.monitor import run_monitor
    from recsys.mlops.train import train_and_register

    if registry.status()["versions"]:
        sys.exit(f"{store} already has registered versions; delete that folder for a fresh run")

    t_all = time.perf_counter()
    parts = D.load("real", a.users or None, seed=0)
    log = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "data": {"source": "Amazon Reviews 2023, Video_Games, 5-core, official timestamp split",
                    "users_sampled": a.users or "all", **{k: int(len(v)) for k, v in parts.items()},
                    "train_fingerprint": D.fingerprint(parts["train"])},
           "env": {"python": platform.python_version(), "machine": platform.platform()},
           "gates": C.Gates().__dict__, "steps": []}

    def step(name, fn):
        t = time.perf_counter()
        print(f"\n=== {name}", flush=True)
        out = fn()
        out = {k: v for k, v in out.items() if k not in ("history",)}
        log["steps"].append({"step": name, "seconds": round(time.perf_counter() - t, 1), "result": out})
        print(json.dumps(out, indent=1, default=str)[:2000], flush=True)
        return out

    base = {"max_epochs": a.max_epochs}

    def candidate(label, params):
        r = step(f"train {label}", lambda: train_and_register(parts, params, data_source="real",
                                                              max_eval_users=a.eval_users))
        return step(f"compare and promote (v{r['version']}: {label})",
                    lambda: registry.compare_and_promote(parts, max_users=a.eval_users))

    candidate("SASRec, default config, seed 0", {**base, "seed": 0})
    for seed in range(1, a.retrain_attempts + 1):
        if candidate(f"routine retrain, seed {seed}", {**base, "seed": seed})["decision"] == "promoted":
            break
    candidate("gate check, 1 epoch at lr 1e-5", {"max_epochs": 1, "lr": 1e-5, "seed": 99})

    if registry.alias_version(C.PREVIOUS):
        step("rollback drill", lambda: registry.rollback("drill: verify the previous champion can be restored"))
    else:
        log["steps"].append({"step": "rollback drill", "result": "skipped: no previous champion "
                                                                  f"(none of {a.retrain_attempts} retrains was "
                                                                  "promoted over v1)"})

    seen = pd.concat([parts["train"], parts["valid"]])
    step("monitor champion on the test period",
         lambda: run_monitor(parts["train"], parts["test"], history=seen, max_users=a.eval_users))
    status = registry.status()
    log["registry"] = status
    log["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log["total_minutes"] = round((time.perf_counter() - t_all) / 60, 1)

    out = ROOT / "results"
    name = "mlops_real_run" + (f"_{a.tag}" if a.tag else "")
    (out / f"{name}.json").write_text(json.dumps(log, indent=2, default=str))
    (out / f"{name}.md").write_text(markdown(log))
    print(f"\nwrote {out / name}.json and .md ({log['total_minutes']} min)")
    mlflow.end_run()


def _fmt(v, pct=False):
    if v is None or v != v:
        return "-"
    return f"{v:.4f}" if not pct else f"{v:.1%}"


def markdown(log: dict) -> str:
    L = ["# MLOps lifecycle on the real Amazon data", "",
         f"{log['data']['source']}; {log['data']['users_sampled']} training users sampled "
         f"({log['data']['train']:,} train / {log['data']['valid']:,} valid / {log['data']['test']:,} test rows). "
         f"Run {log['started']} -> {log['finished']} ({log['total_minutes']} min), Python {log['env']['python']}.", "",
         f"Gates: NDCG@10 >= {log['gates']['min_ndcg']}, coverage >= {log['gates']['min_coverage']}, not significantly "
         f"worse than the champion, mean drop <= {log['gates']['max_relative_drop']:.0%} of its NDCG@10.", "",
         "| step | outcome |", "|---|---|"]
    for s in log["steps"]:
        r = s["result"]
        if isinstance(r, str):
            txt = r
        elif "version" in r and "valid" in r:
            v = r["valid"]
            txt = (f"registered v{r['version']}: validation NDCG@10 {_fmt(v['ndcg@10'])}, Recall@10 "
                   f"{_fmt(v['recall@10'])}, coverage {_fmt(v['coverage'], True)} ({v['users']} users), "
                   f"{s['seconds']:.0f} s")
        elif "decision" in r:
            pair = r.get("paired_ndcg@10")
            d = (f"; paired ΔNDCG@10 {pair['mean_diff']:+.4f} [{pair['ci95'][0]:+.4f}, {pair['ci95'][1]:+.4f}]"
                 if pair else "")
            reason = r["reason"] if isinstance(r["reason"], str) else "; ".join(r["reason"])
            txt = (f"**{r['decision']}** v{r.get('challenger')} vs champion v{r.get('champion') or ' (none)'}"
                   + (f"{d}. {reason}" if r["decision"] != "rejected" else f". {reason}"))
        elif "from" in r:
            txt = f"champion v{r['from']} -> v{r['to']} ({r['reason']})"
        elif "item_popularity_psi" in r:
            txt = (f"champion v{r['champion']}: NDCG@10 {_fmt(r['current_ndcg_at_10'])} on {r['current_users']} test "
                   f"users (validation {_fmt(r['champion_valid_ndcg_at_10'])}); PSI item popularity "
                   f"{r['item_popularity_psi']:.3f}, ratings {r['rating_psi']:.3f}, activity {r['user_activity_psi']:.3f}; "
                   f"unseen items {r['unseen_item_share']:.1%}; retrain recommended: {r['retrain_recommended']}"
                   + (f" ({'; '.join(r['alerts'])})" if r["alerts"] else ""))
        else:
            txt = json.dumps(r, default=str)[:300]
        L.append(f"| {s['step']} | {txt} |")
    L += ["", "Registry aliases at the end: " + ", ".join(f"{k} = v{v}" if v else f"{k} = none"
                                                          for k, v in log["registry"]["aliases"].items()), "",
          "Every decision is also written to the model version's tags in the MLflow registry "
          "(`mlflow ui --backend-store-uri sqlite:///runs/mlops_real[_TAG]/mlruns.db`)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
