import numpy as np
import pandas as pd
import pytest

from recsys import data_amazon as da
from recsys.evaluate import score
from recsys.models import ALS, ItemKNN, Popular

MODELS = [Popular(), ItemKNN(neighbors=20, shrink=5), ALS(factors=8, iterations=8)]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
def test_never_recommends_previously_interacted_items(model, synthetic):
    model.fit(synthetic)
    seen = synthetic.groupby("userId")["itemId"].agg(set)
    recs = model.recommend(list(seen.index), k=10)
    assert recs and all(len(r) == 10 for r in recs.values())
    assert all(not (set(r) & seen[u]) for u, r in recs.items())
    assert isinstance(next(iter(recs.values()))[0], str)   # Amazon ids stay strings


def test_unknown_user_gets_no_recommendations(synthetic):
    assert Popular().fit(synthetic).recommend(["nobody"]) == {}


def test_repeat_reviews_count_once(synthetic):
    dup = synthetic.iloc[[0]].copy()
    m = Popular().fit(pd.concat([synthetic, dup], ignore_index=True))
    assert m.seen.max() == 1


@pytest.mark.parametrize("model", MODELS[1:], ids=lambda m: m.name)
def test_personalised_models_beat_popularity(model, parts):
    """On data with two planted taste groups, personalisation must help."""
    p = da.drop_cold(parts)
    pop = score(Popular().fit(p["train"]), p["train"], p["valid"], n_boot=50)["summary"]
    ours = score(model.fit(p["train"]), p["train"], p["valid"], n_boot=50)["summary"]
    assert ours["ndcg@10"]["mean"] > pop["ndcg@10"]["mean"] + 0.05


def test_als_loss_never_increases(synthetic):
    loss = ALS(factors=8, iterations=10).fit(synthetic).loss_history
    assert all(b <= a * (1 + 1e-9) for a, b in zip(loss, loss[1:])), loss


def test_item_knn_keeps_only_top_neighbours(synthetic):
    m = ItemKNN(neighbors=5).fit(synthetic)
    assert np.diff(m.sim.indptr).max() <= 5 and m.sim.diagonal().sum() == 0
