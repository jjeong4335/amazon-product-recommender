import math

import numpy as np
import pandas as pd

from recsys import evaluate as ev
from recsys.metrics import bootstrap_ci, ndcg_at_k, paired_bootstrap, per_user, recall_at_k
from recsys.models import ItemKNN, Popular


def test_metrics_on_a_hand_checked_example():
    recs, rel = ["a", "b", "c", "d"], {"b", "d", "z"}
    assert recall_at_k(recs, rel, 4) == 2 / 3
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(recs, rel, 4), dcg / idcg)
    assert ndcg_at_k(["b", "d", "z"], rel, 3) == 1.0


def test_user_without_recommendations_scores_zero_not_dropped():
    pu = per_user({"u1": ["x"]}, {"u1": {"x"}, "u2": {"y"}}, k=10)
    assert pu["recall@10"] == {"u1": 1.0, "u2": 0.0}


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    v = np.random.default_rng(1).random(500)
    lo, hi = bootstrap_ci(v, 1000, seed=0)
    assert lo < v.mean() < hi
    assert (lo, hi) == bootstrap_ci(v, 1000, seed=0)


def test_paired_bootstrap_sees_a_consistent_small_gain():
    """B is always 0.01 above A: the separate CIs overlap, the paired one does not."""
    rng = np.random.default_rng(2)
    a = {i: x for i, x in enumerate(rng.random(300))}
    b = {i: x + 0.01 for i, x in a.items()}
    lo_a, hi_a = bootstrap_ci(np.array(list(a.values())))
    lo_b, hi_b = bootstrap_ci(np.array(list(b.values())))
    assert lo_b < hi_a                                        # separate CIs overlap
    d = paired_bootstrap(b, a)
    assert d["significant"] and math.isclose(d["mean_diff"], 0.01) and d["users"] == 300


def test_relevant_items_drop_repeats_and_count_users_left_empty():
    hist = pd.DataFrame({"userId": ["u1", "u2"], "itemId": ["i1", "i5"]})
    part = pd.DataFrame({"userId": ["u1", "u1", "u2"], "itemId": ["i1", "i2", "i5"]})
    rel, emptied = ev.relevant_items(part, hist)
    assert rel == {"u1": {"i2"}} and emptied == 1


def test_run_end_to_end_touches_test_once_and_reports_pairs(parts, monkeypatch):
    calls = []
    real = ev.score

    def spy(model, history, part, n_boot=ev.N_BOOT):
        calls.append(len(history))
        return real(model, history, part, n_boot)

    monkeypatch.setattr(ev, "score", spy)
    grids = {"popular": (Popular, {}), "item_knn": (ItemKNN, {"neighbors": [10, 30], "shrink": [5]})}
    monkeypatch.setattr(ev, "PAIRS", [("item_knn", "popular")])
    rep = ev.run(parts, grids, n_boot=50, log=lambda *_: None)
    n_train = len(ev.da.drop_cold(parts)["train"])
    test_calls = [h for h in calls if h > n_train]            # test history = train + valid
    assert len(test_calls) == 2 and len(calls) == 2 + 3       # one test run per model; 3 valid runs
    assert rep["models"]["item_knn"]["best_params"]["neighbors"] in (10, 30)
    assert "item_knn - popular" in rep["paired"]
    md = ev.results_markdown({"timestamp": rep, "last_out": None})
    assert "TBD" in md and "Paired differences" in md
