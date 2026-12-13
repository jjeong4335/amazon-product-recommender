"""Data for the MLOps commands: the real Amazon split, or a synthetic stand-in.

The synthetic generator exists so the whole lifecycle (train, register,
compare, promote, roll back, monitor) can run in CI and on a laptop without the
~1 GB download. It plants sequential structure SASRec can learn: users belong to
taste groups and mostly walk forward through their group's item chain.
`drift=True` produces a later period in which a block of new items takes over,
so the monitor has something real to detect.
"""
import hashlib

import numpy as np
import pandas as pd


def synthetic(n_users=1500, n_items=300, length=20, groups=6, seed=0, drift=False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2021-01-01", tz="UTC") + (pd.Timedelta(days=400) if drift else pd.Timedelta(0))
    per_group = n_items // groups
    rows = []
    for u in range(n_users):
        g = u % groups
        chain = np.arange(per_group) + g * per_group
        pos = int(rng.integers(per_group))
        start_day = int(rng.integers(0, 300))
        for j in range(length):
            if rng.random() < 0.8:
                pos = (pos + 1) % per_group
                item = int(chain[pos])
            else:
                item = int(rng.integers(n_items))
            if drift and rng.random() < 0.35:
                item = n_items + int(rng.integers(n_items // 5))      # new items appear
            rows.append({"userId": f"u{u}", "itemId": f"i{item:04d}",
                         "rating": float(rng.choice([3.0, 4.0, 5.0], p=[0.2, 0.3, 0.5]) if not drift
                                         else rng.choice([1.0, 3.0, 5.0], p=[0.3, 0.3, 0.4])),
                         "timestamp": t0 + pd.Timedelta(days=start_day + j * 3, minutes=int(rng.integers(1440)))})
    return pd.DataFrame(rows).drop_duplicates(["userId", "itemId"], keep="first")


def time_split(df: pd.DataFrame, valid_q=0.8, test_q=0.9) -> dict:
    """One global cut-off, like the official `timestamp` split."""
    t_val, t_test = df["timestamp"].quantile(valid_q), df["timestamp"].quantile(test_q)
    return {"train": df[df["timestamp"] < t_val], "valid": df[(df["timestamp"] >= t_val) & (df["timestamp"] < t_test)],
            "test": df[df["timestamp"] >= t_test]}


def subsample_users(parts: dict, n_users: int | None, seed: int = 0) -> dict:
    if not n_users:
        return parts
    users = parts["train"]["userId"].unique()
    if n_users >= len(users):
        return parts
    keep = set(np.random.default_rng(seed).choice(users, n_users, replace=False))
    return {k: v[v["userId"].isin(keep)] for k, v in parts.items()}


def load(source: str, n_users: int | None = None, seed: int = 0) -> dict:
    if source == "synthetic":
        parts = time_split(synthetic(seed=seed))
    elif source == "real":
        from recsys import data_amazon as da

        parts = da.load_split("timestamp", da.CATEGORY)
    else:
        raise ValueError("source must be 'real' or 'synthetic'")
    return subsample_users(parts, n_users, seed)


def fingerprint(df: pd.DataFrame) -> dict:
    """Identifies the exact training data a model saw (logged with every run)."""
    key = df[["userId", "itemId"]].astype(str).sort_values(["userId", "itemId"])
    digest = hashlib.sha256(pd.util.hash_pandas_object(key, index=False).values.tobytes()).hexdigest()[:16]
    return {"rows": int(len(df)), "users": int(df["userId"].nunique()), "items": int(df["itemId"].nunique()),
            "min_ts": str(df["timestamp"].min()), "max_ts": str(df["timestamp"].max()), "sha256_16": digest}
