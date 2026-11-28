import pandas as pd
import pytest

from recsys import data_amazon as da
from recsys import evaluate as ev
from recsys import ranker as rk
from recsys.models import ALS, ItemKNN, RecentPopular


def test_rrf_merges_by_rank_without_duplicates():
    merged = rk.rrf_merge([["a", "b", "c"], ["b", "d"]], n=3)
    items = [i for i, _ in merged]
    assert items[0] == "b"                     # in both lists -> highest fused score
    assert len(items) == len(set(items)) == 3
    assert rk.rrf_merge([list("abcdef")] * 2, n=4)[3][0] == "d"


def test_valid_users_split_into_disjoint_halves():
    a, b = rk.split_users([f"u{i}" for i in range(101)], seed=0)
    assert not set(a) & set(b) and len(a) + len(b) == 101
    assert (a, b) == rk.split_users([f"u{i}" for i in range(101)], seed=0)


def test_users_without_positive_candidates_leave_training_but_not_evaluation():
    cands = pd.DataFrame({"userId": ["u1", "u1", "u2", "u2"], "itemId": ["a", "b", "c", "d"],
                          "rrf": [0.2, 0.1, 0.2, 0.1], **{f: 0.0 for f in rk.FEATURES if f != "rrf"}})
    labelled = rk.label(cands, {"u1": {"b"}, "u2": {"zzz"}})   # u2's answer was not retrieved
    kept, dropped = rk.training_groups(labelled)
    assert set(kept["userId"]) == {"u1"} and dropped == 1
    assert "zzz" not in set(labelled["itemId"])                 # never forced into candidates
    assert rk.candidate_recall(labelled, {"u1": {"b"}, "u2": {"zzz"}}) == 0.5


def test_candidate_features_come_from_history_only(parts):
    p = da.drop_cold(parts)
    als = ALS(factors=8, iterations=4).fit(p["train"])
    knn = ItemKNN(neighbors=20).fit(p["train"])
    rp = RecentPopular(days=60).fit(p["train"])
    feats = rk.CandidateFeatures(als, knn, p["train"], recent=rp)
    users = sorted(p["valid"]["userId"].unique())[:10]
    c = feats.build(users)
    assert (c["recent_rank"] <= rk.PER_SOURCE).any()              # recent items are in the pool
    assert list(c.columns[2:]) == rk.FEATURES
    assert c.groupby("userId").size().max() <= rk.N_CANDIDATES
    seen = p["train"].groupby("userId")["itemId"].agg(set)
    assert not any(i in seen[u] for u, i in zip(c["userId"], c["itemId"]))
    pop_from_train = p["train"].groupby("itemId").size()
    row = c.iloc[0]
    assert row["item_pop"] == pop_from_train[row["itemId"]]     # not counted from valid/test


def test_recent_popular_window_ends_at_training_data_not_now(synthetic):
    m = RecentPopular(days=30).fit(synthetic)
    assert m.window_end == synthetic["timestamp"].max()
    recent = synthetic[synthetic["timestamp"] > m.window_end - pd.Timedelta(days=30)]
    top = recent.groupby("itemId").size().idxmax()
    assert m.recommend(["nobody-new"]) == {}
    assert top == m.item_ids[m.pop.argmax()]


def test_ranker_end_to_end(parts):
    pytest.importorskip("lightgbm")
    grids = {"als": (ALS, [{"factors": 8, "reg": 0.1, "alpha": 10, "iterations": 4}]),
             "item_knn": (ItemKNN, {"neighbors": [20], "shrink": [5]})}
    rep = ev.run(parts, grids, n_boot=50, log=lambda *_: None,
                 ranker_grid=[{"num_leaves": 7, "min_child_samples": 5}])
    r = rep["models"]["ranker"]
    assert 0 <= r["candidates"]["recall_test"] <= 1
    assert "ranker - als" in rep["paired"]


def test_ranker_skipped_cleanly_without_lightgbm(parts, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_lgb(name, *a, **k):
        if name == "lightgbm":
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_lgb)
    grids = {"als": (ALS, [{"factors": 8, "reg": 0.1, "alpha": 10, "iterations": 3}]),
             "item_knn": (ItemKNN, {"neighbors": [20], "shrink": [5]})}
    rep = ev.run(parts, grids, n_boot=20, log=lambda *_: None)
    assert rep["ranker_skipped"] == "lightgbm not installed" and "ranker" not in rep["models"]


def test_ranker_plumbing_with_a_stub_lightgbm(parts, monkeypatch):
    """Runs the whole two-stage protocol with a stand-in for LightGBM (scores = RRF),
    so the data flow is checked even where lightgbm can't be installed."""
    import sys
    import types

    import numpy as np

    fits = []

    class StubRanker:
        def __init__(self, **kw):
            self.kw = kw
            self.best_iteration_ = 1

        def fit(self, X, y, group, eval_set, eval_group, eval_at, callbacks):  # old-style signature
            assert list(X.columns) == rk.FEATURES and len(X) == group.sum()
            assert y.groupby(np.repeat(np.arange(len(group)), group)).max().min() == 1  # every group has a positive
            fits.append(len(group))
            self.feature_importances_ = np.ones(len(rk.FEATURES))
            return self

        def predict(self, X):
            return X["rrf"].to_numpy()

    fake = types.SimpleNamespace(LGBMRanker=StubRanker, early_stopping=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "lightgbm", fake)
    grids = {"recent_popular": (RecentPopular, {"days": [60]}),
             "als": (ALS, [{"factors": 8, "reg": 0.1, "alpha": 10, "iterations": 4}]),
             "item_knn": (ItemKNN, {"neighbors": [20], "shrink": [5]})}
    rep = ev.run(parts, grids, n_boot=50, log=lambda *_: None,
                 ranker_grid=[{"num_leaves": 7}, {"num_leaves": 15}])
    r = rep["models"]["ranker"]
    tg = r["training_groups"]
    assert len(fits) == 2                                        # one fit per setting
    assert fits[0] == tg["users_A"] - tg["A_dropped_no_positive"]
    assert r["test"]["users"] == rep["models"]["als"]["test"]["users"]   # same test users as ALS
    assert set(rep["paired"]) >= {"ranker - als", "ranker - item_knn", "ranker - recent_popular"}
    md = ev.results_markdown({"timestamp": rep, "last_out": None})
    assert "candidate recall" in md and "recent_popular" in md


def test_broken_lightgbm_install_skips_ranker_and_keeps_base_results(parts, monkeypatch):
    """macOS without libomp: `import lightgbm` raises OSError, not ImportError."""
    import builtins
    real_import = builtins.__import__

    def broken(name, *a, **k):
        if name == "lightgbm":
            raise OSError("dlopen(lib_lightgbm.dylib): Library not loaded: @rpath/libomp.dylib")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", broken)
    saved = []
    grids = {"als": (ALS, [{"factors": 8, "reg": 0.1, "alpha": 10, "iterations": 3}]),
             "item_knn": (ItemKNN, {"neighbors": [20], "shrink": [5]})}
    rep = ev.run(parts, grids, n_boot=20, log=lambda *_: None, checkpoint=lambda r: saved.append(set(r["models"])))
    assert rep["ranker_skipped"].startswith("lightgbm could not load")
    assert saved == [{"als", "item_knn"}]          # checkpoint written before the ranker was tried


def test_vectorised_build_matches_reference(parts):
    import numpy as np
    p = da.drop_cold(parts)
    als = ALS(factors=8, iterations=3).fit(p["train"])
    knn = ItemKNN(neighbors=20).fit(p["train"])
    f = rk.CandidateFeatures(als, knn, p["train"], recent=RecentPopular(days=60).fit(p["train"]))
    users = sorted(p["valid"]["userId"].unique())
    a, b = f.build(users, batch=5), f.build_reference(users)
    assert (a[["userId", "itemId"]].values == b[["userId", "itemId"]].values).all()
    for c in rk.FEATURES:
        assert np.allclose(a[c].astype(float), b[c].astype(float), rtol=1e-5, atol=1e-6, equal_nan=True), c


def test_ranker_user_cap_is_deterministic_and_bounded():
    users = [f"u{i}" for i in range(50)]
    assert ev.cap_users(users, 10) == ev.cap_users(users, 10) and len(ev.cap_users(users, 10)) == 10
    assert ev.cap_users(users, 100) == users


def test_a_sequential_model_as_fourth_source(parts):
    """With seq= set (SASRec in practice; ALS stands in here, no torch needed): two extra
    features, candidates from all four sources, and build() still equals build_reference()."""
    import numpy as np

    from recsys.models import ALS, ItemKNN, RecentPopular
    tr = parts["train"]
    als, knn = ALS(factors=8, iterations=3).fit(tr), ItemKNN(neighbors=20).fit(tr)
    rp, seq = RecentPopular(days=90).fit(tr), ALS(factors=4, iterations=2, seed=1).fit(tr)
    f = rk.CandidateFeatures(als, knn, tr, recent=rp, seq=seq)
    users = sorted(tr["userId"].unique())[:12]
    a, b = f.build(users, batch=5), f.build_reference(users)
    assert list(a.columns[2:]) == rk.FEATURES + rk.SEQ_FEATURES == rk.feature_cols(a)
    assert (a[["userId", "itemId"]].values == b[["userId", "itemId"]].values).all()
    for c in rk.FEATURES + rk.SEQ_FEATURES:
        assert np.allclose(a[c].astype(float), b[c].astype(float), rtol=1e-5, atol=1e-6, equal_nan=True), c
    top = seq.recommend(users[:1], k=rk.PER_SOURCE)[users[0]]
    got = set(a[a["userId"] == users[0]]["itemId"])
    assert set(top) <= got                                   # the fourth source's list is in the union
    assert rk.feature_cols(rk.CandidateFeatures(als, knn, tr, recent=rp).build(users[:3])) == rk.FEATURES
