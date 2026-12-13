"""Data-drift and recommendation-quality monitoring for the serving champion.

Compares a new batch of interactions (the "current" window) with the data the
champion was trained on (the "reference"), and scores the champion on the new
batch:

  item_popularity_psi   PSI over reference-popularity deciles (+ an "unseen item" bin)
  rating_psi            PSI of the 1-5 star distribution
  user_activity_psi     PSI of interactions per user
  unseen_item_share     share of new interactions on items the model cannot score
  ndcg_drop             relative fall of NDCG@10 on the new batch vs the champion's validation NDCG
  coverage, mean_rec_popularity   recommendation quality without labels

PSI (population stability index) = sum((cur - ref) * ln(cur / ref)) over bins.
Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
Implemented here (a few lines of numpy) rather than through Evidently, to keep
the dependency footprint of the training image small.
"""
import json

import mlflow
import numpy as np
import pandas as pd

from recsys.mlops import config as C
from recsys.mlops.evaluation import score_pyfunc

THRESHOLDS = {"psi": 0.2, "unseen_item_share": 0.2, "ndcg_drop": 0.3}
EPS = 1e-4


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(np.asarray(ref, float) / max(np.sum(ref), 1), EPS, None)
    cur = np.clip(np.asarray(cur, float) / max(np.sum(cur), 1), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def item_popularity_bins(ref_df: pd.DataFrame, cur_df: pd.DataFrame, bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    pop = ref_df["itemId"].value_counts()
    rank = pd.Series(np.arange(len(pop)), index=pop.index)
    decile = (rank * bins // max(len(pop), 1)).astype(int)            # 0 = most popular tenth
    ref_bin = ref_df["itemId"].map(decile)
    cur_bin = cur_df["itemId"].map(decile).fillna(bins).astype(int)    # bin `bins` = unseen item
    return (np.bincount(ref_bin, minlength=bins + 1), np.bincount(cur_bin, minlength=bins + 1))


def activity_bins(df: pd.DataFrame) -> np.ndarray:
    counts = df.groupby("userId").size()
    edges = [0, 1, 2, 3, 5, 10, 20, np.inf]
    return np.histogram(counts, bins=edges)[0]


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Item-popularity deciles come from the whole reference; the other distributions are
    compared against the most recent reference window of the same length as `current`,
    because per-user activity and the rating mix depend on how long the window is."""
    span = current["timestamp"].max() - current["timestamp"].min()
    recent = reference[reference["timestamp"] >= reference["timestamp"].max() - span]
    r_items, c_items = item_popularity_bins(reference, current)
    ratings = [1.0, 2.0, 3.0, 4.0, 5.0]
    r_rat = recent["rating"].round().value_counts().reindex(ratings, fill_value=0).to_numpy()
    c_rat = current["rating"].round().value_counts().reindex(ratings, fill_value=0).to_numpy()
    known = set(reference["itemId"])
    return {"item_popularity_psi": psi(r_items, c_items), "rating_psi": psi(r_rat, c_rat),
            "user_activity_psi": psi(activity_bins(recent), activity_bins(current)),
            "unseen_item_share": float((~current["itemId"].isin(known)).mean()),
            "reference_rows": int(len(reference)), "reference_window_rows": int(len(recent)),
            "current_rows": int(len(current))}


def run_monitor(reference: pd.DataFrame, current: pd.DataFrame, history: pd.DataFrame | None = None,
                max_users: int | None = 3000, log: bool = True) -> dict:
    """reference: the champion's training data; current: the new batch to check;
    history: interactions to build each user's input sequence from (defaults to reference)."""
    mlflow.set_tracking_uri(C.tracking_uri())
    client = mlflow.MlflowClient()
    champ = client.get_model_version_by_alias(C.MODEL_NAME, C.CHAMPION)
    report = {"champion": champ.version, **drift_report(reference, current)}
    model = mlflow.pyfunc.load_model(f"models:/{C.MODEL_NAME}@{C.CHAMPION}")
    ev = score_pyfunc(model, history if history is not None else reference, current, max_users=max_users)
    s = ev["summary"]
    base = float(champ.tags.get("valid_ndcg_at_10", "nan"))
    report.update({"current_ndcg_at_10": s["ndcg@10"], "current_users": s["users"], "coverage": s["coverage"],
                   "mean_rec_popularity": s["mean_rec_popularity"], "champion_valid_ndcg_at_10": base,
                   "ndcg_drop": (base - s["ndcg@10"]) / base if base and base == base and base > 0 else 0.0})
    alerts = []
    for key in ("item_popularity_psi", "rating_psi", "user_activity_psi"):
        if report[key] > THRESHOLDS["psi"]:
            alerts.append(f"{key} {report[key]:.3f} > {THRESHOLDS['psi']}")
    if report["unseen_item_share"] > THRESHOLDS["unseen_item_share"]:
        alerts.append(f"unseen_item_share {report['unseen_item_share']:.1%} > {THRESHOLDS['unseen_item_share']:.0%}")
    if report["ndcg_drop"] > THRESHOLDS["ndcg_drop"]:
        alerts.append(f"NDCG@10 fell {report['ndcg_drop']:.0%} vs validation (> {THRESHOLDS['ndcg_drop']:.0%})")
    report["alerts"] = alerts
    report["retrain_recommended"] = bool(alerts)
    if log:
        mlflow.set_experiment(C.MONITOR_EXPERIMENT)
        with mlflow.start_run(run_name=f"monitor-v{champ.version}"):
            mlflow.log_metrics({k: v for k, v in report.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
            mlflow.set_tags({"champion_version": champ.version, "retrain_recommended": str(report["retrain_recommended"])})
            mlflow.log_text(json.dumps(report, indent=2), "monitor_report.json")
    return report
