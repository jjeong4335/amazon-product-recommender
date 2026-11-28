import math

import pandas as pd

from recsys.metrics import evaluate, ndcg_at_k, precision_at_k, recall_at_k
from recsys.split import relevant_items, time_split


def test_metrics_on_a_hand_checked_example():
    recs, rel = [1, 2, 3, 4], {2, 4, 9}
    assert precision_at_k(recs, rel, 4) == 0.5
    assert recall_at_k(recs, rel, 4) == 2 / 3
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(recs, rel, 4), dcg / idcg)
    assert ndcg_at_k([2, 4, 9], rel, 3) == 1.0


def test_evaluate_coverage_and_user_count():
    m = evaluate({1: [10, 11], 2: [10, 12], 3: [99]}, {1: {10}, 2: {13}}, k=2, n_items=10)
    assert m["users"] == 2 and m["coverage"] == 3 / 10


def test_time_split_never_leaks_the_future(synthetic):
    ratings, _ = synthetic
    s = time_split(ratings)
    assert s.train["timestamp"].max() < s.val["timestamp"].min()
    assert s.val["timestamp"].max() < s.test["timestamp"].min()
    assert set(s.val["userId"]) <= set(s.train["userId"])          # warm users only
    assert len(s.train) + len(s.val) + len(s.test) + 0 <= len(ratings)


def test_relevant_items_excludes_history_and_dislikes():
    hist = pd.DataFrame({"userId": [1], "movieId": [5], "rating": [5.0]})
    part = pd.DataFrame({"userId": [1, 1, 1], "movieId": [5, 6, 7], "rating": [5.0, 4.0, 2.0]})
    assert relevant_items(part, hist) == {1: {6}}
