"""SASRec on sequences with an obvious order (needs torch; skipped without it)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from recsys.models.sasrec import SASRec, _ndcg_at_10  # noqa: E402


def chains(n_users=300, n_items=40, length=8, seed=0):
    """Each user walks item i, i+1, i+2, ... (mod n_items): the next item is predictable from the last."""
    rng = np.random.default_rng(seed)
    rows, t0 = [], pd.Timestamp("2020-01-01", tz="UTC")
    for u in range(n_users):
        start = int(rng.integers(n_items))
        for j in range(length):
            rows.append({"userId": f"u{u}", "itemId": f"i{(start + j) % n_items:02d}", "rating": 5.0,
                         "timestamp": t0 + pd.Timedelta(days=j)})
    return pd.DataFrame(rows)


def test_ndcg_helper():
    s = np.array([[0.1, 0.9, 0.5], [0.9, 0.1, 0.5]])
    assert _ndcg_at_10(s, np.array([1, 1])) == pytest.approx((1.0 + 1 / np.log2(4)) / 2)


def test_learns_the_next_item_and_never_recommends_seen_items():
    df = chains()
    m = SASRec(dim=32, layers=1, max_len=10, max_epochs=25, patience=5, monitor_users=60, batch=64).fit(df)
    users = [f"u{u}" for u in range(50)]
    recs = m.recommend(users, k=3)
    seen = df.groupby("userId")["itemId"].agg(set)
    last = df.sort_values("timestamp").groupby("userId")["itemId"].last()
    hits = 0
    for u in users:
        assert not set(recs[u]) & seen[u]
        nxt = f"i{(int(last[u][1:]) + 1) % 40:02d}"
        hits += nxt in recs[u]
    assert hits / len(users) > 0.6                           # far above chance (3 / 32 unseen items)
    assert m.history and 1 <= m.best_epoch <= len(m.history)


def test_same_seed_same_result():
    df = chains(n_users=80)
    a = SASRec(dim=16, layers=1, max_len=8, max_epochs=2, monitor_users=20, seed=3).fit(df)
    b = SASRec(dim=16, layers=1, max_len=8, max_epochs=2, monitor_users=20, seed=3).fit(df)
    rows = np.arange(5)
    assert np.allclose(a.scores(rows), b.scores(rows))
