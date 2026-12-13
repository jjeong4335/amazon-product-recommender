"""Train SASRec, log everything needed to reproduce it, register it as the challenger.

Logged per run:
  params    every hyperparameter, plus the loss and optimizer actually used
  metrics   training loss and the held-out-in-train NDCG@10 per epoch (step = epoch),
            then NDCG@10 / Recall@10 / coverage on the validation period
  tags      data fingerprint (rows, users, items, time range, content hash), git commit
  artifacts the pyfunc model (weights + item vocabulary + config), per-epoch history,
            per-user validation NDCG (for paired comparison), environment info
"""
import json
import subprocess
import tempfile
import time
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from recsys.env import run_info
from recsys.mlops import config as C
from recsys.mlops.data import fingerprint
from recsys.mlops.evaluation import score_pyfunc
from recsys.mlops.model import SASRecPyfunc, save_artifacts

DEFAULTS = {"dim": 64, "layers": 2, "heads": 1, "max_len": 50, "dropout": 0.2, "lr": 1e-3, "batch": 256,
            "max_epochs": 30, "patience": 3, "monitor_users": 2000, "seed": 0}
# what SASRec._fit actually does; logged so a reader of the run doesn't have to open the code
FIXED = {"loss": "binary cross-entropy, 1 sampled negative per position (Kang & McAuley 2018)",
         "optimizer": "Adam(betas=(0.9, 0.98))", "early_stopping": "NDCG@10 on last item held out inside train",
         "negatives": "uniform over items, redrawn if the user reviewed them"}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train_and_register(parts: dict[str, pd.DataFrame], params: dict | None = None, data_source: str = "real",
                       max_eval_users: int | None = 5000, register: bool = True) -> dict:
    from recsys.models.sasrec import SASRec

    p = {**DEFAULTS, **(params or {})}
    mlflow.set_tracking_uri(C.tracking_uri())
    mlflow.set_experiment(C.EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params({**p, **FIXED, "data_source": data_source})
        fp = fingerprint(parts["train"])
        mlflow.set_tags({"git_commit": _git_commit(), "data_source": data_source,
                         **{f"data.{k}": v for k, v in fp.items()}})

        t0 = time.perf_counter()
        model = SASRec(**p).fit(parts["train"])
        fit_s = time.perf_counter() - t0
        for h in model.history:
            mlflow.log_metrics({"train_loss": h["loss"], "monitor_ndcg_at_10": h["monitor_ndcg@10"]}, step=h["epoch"])
        mlflow.log_metrics({"fit_seconds": fit_s, "best_epoch": model.best_epoch, "epochs_run": len(model.history)})

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = save_artifacts(model, tmp)
            (Path(tmp) / "history.json").write_text(json.dumps(model.history, indent=1))
            (Path(tmp) / "run_info.json").write_text(json.dumps(run_info(p["seed"]), indent=1))
            mlflow.log_artifact(str(Path(tmp) / "history.json"))
            mlflow.log_artifact(str(Path(tmp) / "run_info.json"))
            example = pd.DataFrame({"history": [[str(model.item_ids[0]), str(model.item_ids[1])]]})
            # declaring `k` in the signature is what lets callers pass params={"k": ...}
            signature = infer_signature(example, [[str(i) for i in model.item_ids[:C.K]]], params={"k": C.K})
            info = mlflow.pyfunc.log_model(
                name="model", python_model=SASRecPyfunc(), artifacts=artifacts,
                code_paths=[str(Path(__file__).resolve().parents[1])], signature=signature, input_example=example,
                registered_model_name=C.MODEL_NAME if register else None)

        # validate through the logged artifact, not the in-memory object: this is what will be served
        loaded = mlflow.pyfunc.load_model(info.model_uri)
        ev = score_pyfunc(loaded, parts["train"], parts["valid"], n_items=len(model.item_ids),
                          max_users=max_eval_users)
        s = ev["summary"]
        mlflow.log_metrics({"valid_ndcg_at_10": s["ndcg@10"], "valid_recall_at_10": s["recall@10"],
                            "valid_coverage": s["coverage"], "valid_users": s["users"],
                            "valid_mean_rec_popularity": s["mean_rec_popularity"]})
        mlflow.log_dict(ev["per_user"]["ndcg@10"], "eval/valid_per_user_ndcg.json")

        version = None
        if register:
            version = str(info.registered_model_version)
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(C.MODEL_NAME, C.CHALLENGER, version)
            client.set_model_version_tag(C.MODEL_NAME, version, "valid_ndcg_at_10", f"{s['ndcg@10']:.5f}")
            client.set_model_version_tag(C.MODEL_NAME, version, "data.sha256_16", fp["sha256_16"])
        return {"run_id": run.info.run_id, "version": version, "valid": s, "model_uri": info.model_uri,
                "history": model.history}
