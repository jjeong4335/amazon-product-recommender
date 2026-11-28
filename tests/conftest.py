"""Synthetic MovieLens-shaped data with a planted structure:
two taste groups, each mostly watching its own cluster of movies. A working
personalised model must beat popularity here; a broken one can't."""
import numpy as np
import pandas as pd
import pytest


def make_data(n_users=120, n_items=80, per_user=25, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2020-01-01", tz="UTC")
    half = n_items // 2
    for u in range(1, n_users + 1):
        group = u % 2
        own = np.arange(1, half + 1) + group * half          # movieIds of the user's cluster
        other = np.arange(1, half + 1) + (1 - group) * half
        picks = np.concatenate([rng.choice(own, int(per_user * 0.9), replace=False),
                                rng.choice(other, per_user - int(per_user * 0.9), replace=False)])
        for m in picks:
            liked = m in own
            rows.append({"userId": u, "movieId": int(m),
                         "rating": float(rng.choice([4.0, 4.5, 5.0]) if liked else rng.choice([2.0, 3.0])),
                         "timestamp": start + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * 365)))})
    ratings = pd.DataFrame(rows)
    movies = pd.DataFrame({"movieId": range(1, n_items + 1),
                           "title": [f"Movie {i}" for i in range(1, n_items + 1)],
                           "genres": [["Drama"] if i <= half else ["Comedy"] for i in range(1, n_items + 1)]})
    return ratings, movies


@pytest.fixture
def synthetic():
    return make_data()
