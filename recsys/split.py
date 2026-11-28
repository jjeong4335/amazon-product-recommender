"""Global time split: train on the past, tune on the next slice, test on the latest.

A random split leaks the future (the model sees ratings made after the ones it
is asked to predict), which makes every model look better than it would be in
production. Here every validation/test rating is later than every training
rating. Only users who also have training history are evaluated (warm users);
cold-start users are counted and reported, not silently dropped.
"""
from dataclasses import dataclass

import pandas as pd

LIKE_THRESHOLD = 4.0  # a "relevant" item = rated >= 4.0 (same rule as recco's "liked")


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_cutoff: pd.Timestamp
    test_cutoff: pd.Timestamp
    cold_users_val: int
    cold_users_test: int


def time_split(ratings: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.1) -> Split:
    r = ratings.sort_values("timestamp")
    val_cutoff = r["timestamp"].quantile(1 - val_frac - test_frac)
    test_cutoff = r["timestamp"].quantile(1 - test_frac)
    train = r[r["timestamp"] < val_cutoff]
    val = r[(r["timestamp"] >= val_cutoff) & (r["timestamp"] < test_cutoff)]
    test = r[r["timestamp"] >= test_cutoff]

    def warm(part, history):
        known = set(history["userId"])
        return part[part["userId"].isin(known)], part.loc[~part["userId"].isin(known), "userId"].nunique()

    val_w, cold_val = warm(val, train)
    # at test time the model may be retrained on train + val
    test_w, cold_test = warm(test, pd.concat([train, val]))
    return Split(train, val_w, test_w, val_cutoff, test_cutoff, cold_val, cold_test)


def relevant_items(part: pd.DataFrame, history: pd.DataFrame) -> dict[int, set[int]]:
    """Liked items per user in an evaluation slice, minus items already rated in history
    (re-rating a movie you already saw isn't a recommendation)."""
    seen = history.groupby("userId")["movieId"].agg(set).to_dict()
    liked = part[part["rating"] >= LIKE_THRESHOLD].groupby("userId")["movieId"].agg(set)
    out = {}
    for u, items in liked.items():
        items = items - seen.get(u, set())
        if items:
            out[u] = items
    return out
