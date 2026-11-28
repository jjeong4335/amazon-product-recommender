import numpy as np
import pytest

from recsys.evaluate import score
from recsys.models import ALS, GenrePopular, ItemKNN, Popular
from recsys.split import time_split

MODELS = [Popular(), GenrePopular(), ItemKNN(neighbors=20, shrink=5), ALS(factors=8, iterations=8)]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
def test_never_recommends_seen_items(model, synthetic):
    ratings, movies = synthetic
    model.fit(ratings, movies)
    seen = ratings.groupby("userId")["movieId"].agg(set)
    recs = model.recommend(list(seen.index), k=10)
    assert recs and all(len(r) == 10 for r in recs.values())
    assert all(not (set(r) & seen[u]) for u, r in recs.items())


def test_unknown_user_gets_no_recommendations(synthetic):
    ratings, movies = synthetic
    assert Popular().fit(ratings, movies).recommend([99999]) == {}


@pytest.mark.parametrize("model", MODELS[1:], ids=lambda m: m.name)
def test_personalised_models_beat_popularity(model, synthetic):
    """On data with two planted taste groups, personalisation must help."""
    ratings, movies = synthetic
    s = time_split(ratings, val_frac=0.0, test_frac=0.2)
    pop = score(Popular().fit(s.train, movies), s.train, s.test, ratings["movieId"].nunique())
    ours = score(model.fit(s.train, movies), s.train, s.test, ratings["movieId"].nunique())
    assert ours["ndcg@10"] > pop["ndcg@10"] + 0.05, (ours["ndcg@10"], pop["ndcg@10"])


def test_als_loss_never_increases(synthetic):
    ratings, movies = synthetic
    loss = ALS(factors=8, iterations=10).fit(ratings, movies).loss_history
    assert all(b <= a * (1 + 1e-9) for a, b in zip(loss, loss[1:])), loss


def test_item_knn_keeps_only_top_neighbours(synthetic):
    ratings, movies = synthetic
    m = ItemKNN(neighbors=5).fit(ratings, movies)
    per_row = np.diff(m.sim.indptr)
    assert per_row.max() <= 5 and m.sim.diagonal().sum() == 0
