"""Command line for the model lifecycle.

    python -m recsys.mlops.pipeline train     --data real [--users 20000] [--max-epochs 10]
    python -m recsys.mlops.pipeline promote   --data real          # compare challenger vs champion, promote if gates pass
    python -m recsys.mlops.pipeline retrain   --data real          # train + promote: what the scheduled workflow runs
    python -m recsys.mlops.pipeline rollback  --reason "..."       # champion <- previous
    python -m recsys.mlops.pipeline monitor   --data real          # drift + quality on the newest period
    python -m recsys.mlops.pipeline status

`--data synthetic` runs the same lifecycle on generated data (seconds, no download).
For `monitor`, the reference is train and the "new batch" is the test period
(for synthetic data, add --drift to monitor a shifted later period instead).
Tracking store: MLFLOW_TRACKING_URI (default sqlite:///mlruns.db; `mlflow ui
--backend-store-uri sqlite:///mlruns.db` to browse it).
"""
import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # macOS: torch + lightgbm OpenMP runtimes

from recsys.mlops import data as D  # noqa: E402
from recsys.mlops import registry  # noqa: E402


def _parts(args):
    return D.load(args.data, args.users, args.seed)


def _print(obj):
    print(json.dumps(obj, indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="recsys.mlops.pipeline")
    ap.add_argument("command", choices=["train", "promote", "retrain", "rollback", "monitor", "status"])
    ap.add_argument("--data", default="synthetic", choices=["real", "synthetic"])
    ap.add_argument("--users", type=int, default=None, help="subsample this many training users")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-users", type=int, default=5000)
    ap.add_argument("--reason", default="manual rollback")
    ap.add_argument("--drift", action="store_true", help="synthetic monitor only: check a shifted later period")
    ap.add_argument("--fail-on-reject", action="store_true", help="exit 1 if the challenger is rejected")
    args = ap.parse_args(argv)

    if args.command == "status":
        return _print(registry.status())
    if args.command == "rollback":
        return _print(registry.rollback(args.reason))

    parts = _parts(args)
    params = {"dim": args.dim, "layers": args.layers, "max_epochs": args.max_epochs, "lr": args.lr,
              "seed": args.seed}
    if args.command in ("train", "retrain"):
        from recsys.mlops.train import train_and_register

        res = train_and_register(parts, params, data_source=args.data, max_eval_users=args.eval_users)
        _print({k: v for k, v in res.items() if k != "history"})
    if args.command in ("promote", "retrain"):
        res = registry.compare_and_promote(parts, max_users=args.eval_users)
        _print(res)
        if args.fail_on_reject and res["decision"] == "rejected":
            sys.exit(1)
    if args.command == "monitor":
        from recsys.mlops.monitor import run_monitor

        import pandas as pd

        seen = pd.concat([parts["train"], parts["valid"]])       # everything before the new batch
        if args.drift and args.data == "synthetic":
            current = D.synthetic(seed=args.seed + 1, drift=True)
            current = current[current["userId"].isin(set(seen["userId"]))]
        else:
            current = parts["test"]
        rep = run_monitor(parts["train"], current, history=seen, max_users=args.eval_users)
        _print(rep)


if __name__ == "__main__":
    main()
