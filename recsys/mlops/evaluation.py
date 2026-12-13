"""Scores any registered model through its pyfunc interface, so champion and
challenger are compared by the same code on the same users."""
import numpy as np
import pandas as pd

from recsys.evaluate import relevant_items
from recsys.metrics import bootstrap_ci, coverage, per_user
from recsys.mlops.config import K


def histories(history: pd.DataFrame, users) -> pd.DataFrame:
    h = history.sort_values(["timestamp", "itemId"], kind="stable").groupby("userId")["itemId"].agg(list)
    return pd.DataFrame({"userId": list(users), "history": [h.get(u, []) for u in users]})


def score_pyfunc(model, history: pd.DataFrame, part: pd.DataFrame, n_items: int | None = None,
                 max_users: int | None = None, seed: int = 0) -> dict:
    """Per-user NDCG/Recall@K plus summary, for users known to `history`."""
    rel, _ = relevant_items(part, history)
    known = set(history["userId"].unique())
    users = sorted(u for u in rel if u in known)
    if max_users and len(users) > max_users:
        users = sorted(np.random.default_rng(seed).choice(users, max_users, replace=False).tolist())
    rel = {u: rel[u] for u in users}
    inp = histories(history, users)
    recs = dict(zip(users, model.predict(inp[["history"]], params={"k": K}))) if users else {}
    pu = per_user(recs, rel, K)
    summary = {"users": len(users)}
    for metric, by_user in pu.items():
        v = np.array(list(by_user.values()))
        summary[metric] = float(v.mean()) if len(v) else float("nan")
        summary[metric + "_ci95"] = list(bootstrap_ci(v)) if len(v) else [float("nan")] * 2
    summary["coverage"] = coverage(recs, users, K, n_items or history["itemId"].nunique())
    pop = history["itemId"].value_counts()
    summary["mean_rec_popularity"] = float(np.mean([pop.get(i, 0) for r in recs.values() for i in r])) if recs else 0.0
    return {"summary": summary, "per_user": pu, "recs": recs}
