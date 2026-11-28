"""Synthetic Amazon-shaped data with a planted structure: two taste groups,
each mostly interacting with its own cluster of items. A working
personalised model must beat popularity here; a broken one can't."""
import numpy as np
import pandas as pd
import pytest


def make_data(n_users=120, n_items=80, per_user=25, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2020-01-01", tz="UTC")
    half = n_items // 2
    for u in range(n_users):
        group = u % 2
        own = np.arange(half) + group * half
        other = np.arange(half) + (1 - group) * half
        picks = np.concatenate([rng.choice(own, int(per_user * 0.9), replace=False),
                                rng.choice(other, per_user - int(per_user * 0.9), replace=False)])
        for m in picks:
            rows.append({"userId": f"u{u}", "itemId": f"i{m}",
                         "rating": float(rng.choice([4.0, 5.0]) if m in own else rng.choice([2.0, 3.0])),
                         "timestamp": start + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * 365)))})
    return pd.DataFrame(rows)


def timestamp_parts(df: pd.DataFrame, valid_q=0.8, test_q=0.9) -> dict:
    """Same idea as the official `timestamp` split: one global cut-off for everyone."""
    t_val, t_test = df["timestamp"].quantile(valid_q), df["timestamp"].quantile(test_q)
    return {"train": df[df["timestamp"] < t_val],
            "valid": df[(df["timestamp"] >= t_val) & (df["timestamp"] < t_test)],
            "test": df[df["timestamp"] >= t_test]}


@pytest.fixture
def synthetic():
    return make_data()


@pytest.fixture
def parts(synthetic):
    return timestamp_parts(synthetic)
