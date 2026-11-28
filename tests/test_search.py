"""Search modes and rank fusion, on an in-memory repository and a fake embedder."""
import pytest

from serving.service import NotReady, Service, rrf
from tests.test_service import FakeRepo


class SearchRepo(FakeRepo):
    titles = {"a": "zelda breath of the wild", "b": "mario kart", "c": "racing wheel", "d": "zelda link"}

    def search(self, q, k, any_term=False):
        words = q.lower().split()
        match = (any if any_term else all)
        return [{"item_id": i, "title": t} for i, t in sorted(self.titles.items())
                if match(w in t.split() for w in words)][:k]

    def semantic_search(self, vector, k):
        # fake: the vector is a ranking of item ids
        return [{"item_id": i, "title": self.titles[i]} for i in vector][:k]


class OrderEmbedder:
    """'driving' queries -> racing items first; anything else -> zelda items first."""
    def embed(self, texts):
        return [["c", "b", "a", "d"] if "driving" in t else ["d", "a", "b", "c"] for t in texts]


def test_rrf_rewards_items_in_both_lists():
    out = rrf([[{"item_id": "x"}, {"item_id": "y"}], [{"item_id": "y"}, {"item_id": "z"}]], 3)
    assert [x["item_id"] for x in out] == ["y", "x", "z"]          # y: 1/62 + 1/61
    assert out[0]["score"] == pytest.approx(1 / 62 + 1 / 61)


def test_modes():
    svc = Service(SearchRepo(), embedder=OrderEmbedder())
    assert [x["item_id"] for x in svc.search("zelda wild", 5)["items"]] == ["a"]           # every word
    assert svc.search("car for driving", 5)["items"] == []                                  # keyword misses
    assert [x["item_id"] for x in svc.search("car for driving", 2, "semantic")["items"]] == ["c", "b"]
    h = svc.search("mario driving", 4, "hybrid")
    assert h["mode"] == "hybrid" and h["items"][0]["item_id"] == "b"                         # in both lists


def test_bad_mode_and_missing_embedder():
    with pytest.raises(ValueError):
        Service(SearchRepo(), embedder=OrderEmbedder()).search("x", 5, "fuzzy")
    with pytest.raises(NotReady):
        Service(SearchRepo()).search("x", 5, "semantic")
    assert Service(SearchRepo()).search("zelda", 5)["mode"] == "keyword"                   # keyword needs no model
