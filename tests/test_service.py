"""Serving rules, with an in-memory repository (no database, no web framework)."""
import pytest

from serving.service import MAX_K, NotFound, NotReady, Service


class FakeRepo:
    def __init__(self, version="v1", db_up=True):
        self.version, self.db_up = version, db_up
        self.recs = {"u1": [{"rank": r, "item_id": f"i{r}"} for r in range(1, 31)]}
        self.fb = [{"rank": r, "item_id": f"hot{r}"} for r in range(1, 101)]
        self.nb = {"i1": [{"rank": 1, "item_id": "i2"}]}

    def active_version(self):
        return self.version

    def recommendations(self, version, user_id, k):
        return self.recs.get(user_id, [])[:k]

    def fallback(self, version, k):
        return self.fb[:k]

    def neighbors(self, version, item_id, k):
        return self.nb.get(item_id) if item_id in self.nb else None

    def search(self, q, k, any_term=False):
        return [{"item_id": "i1", "title": q}][:k]

    def ping(self):
        return self.db_up

    def browse(self, filters, vector, k):
        self.last_browse = (filters, vector, k)
        return [{"item_id": "i1"}][:k]

    def facets(self):
        return {"systems": [{"system": "PC", "older": False, "n": 3}], "rated": [], "kinds": []}

    def trending(self, version, kind, k):
        return [{"rank": r, "item_id": f"{kind}{r}"} for r in range(1, 101)][:k]

    def item(self, item_id):
        return {"item_id": item_id, "title": f"Title {item_id}"} if item_id in ("i1", "i2") else None


def test_known_user_gets_personalized_list_with_version():
    r = Service(FakeRepo()).recommend("u1", 5)
    assert r["source"] == "personalized" and r["model_version"] == "v1"
    assert [x["item_id"] for x in r["items"]] == ["i1", "i2", "i3", "i4", "i5"]


def test_unknown_user_gets_labelled_cold_start_fallback():
    r = Service(FakeRepo()).recommend("never-seen", 3)
    assert r["source"] == "fallback_cold_start" and r["items"][0]["item_id"] == "hot1"


@pytest.mark.parametrize("k", [0, MAX_K + 1, -5])
def test_k_out_of_range_is_rejected(k):
    with pytest.raises(ValueError):
        Service(FakeRepo()).recommend("u1", k)


def test_no_active_version_means_not_ready():
    with pytest.raises(NotReady):
        Service(FakeRepo(version=None)).recommend("u1")


def test_unknown_item_is_not_found_and_empty_query_is_rejected():
    svc = Service(FakeRepo())
    with pytest.raises(NotFound):
        svc.similar("nope")
    with pytest.raises(ValueError):
        svc.search("   ")
    with pytest.raises(ValueError):
        svc.search("x" * 201)


def test_health_reports_degraded_when_db_down():
    assert Service(FakeRepo(db_up=False)).health() == {"status": "degraded", "database": False, "model_version": None}
    assert Service(FakeRepo()).health()["status"] == "ok"


def test_browse_validates_filters_and_embeds_only_with_a_query():
    class Emb:
        def embed(self, texts):
            return [[0.1, 0.2] for _ in texts]
    repo = FakeRepo()
    svc = Service(repo, embedder=Emb())
    r = svc.browse("", 5, system="PC", rating_min=4.0)
    assert r["filters"] == {"system": "PC", "rating_min": 4.0} and repo.last_browse[1] is None
    svc.browse("racing", 5)
    assert repo.last_browse[1] == [0.1, 0.2]
    for bad in ({"kind": "toy"}, {"year_min": 1900}, {"rating_min": 6}, {"system": "x" * 61}):
        with pytest.raises(ValueError):
            svc.browse("", 5, **bad)
    with pytest.raises(NotReady):
        Service(FakeRepo()).browse("racing", 5)                    # a query needs the embedding model
    assert Service(FakeRepo()).browse("", 5)["items"]              # filters alone don't
    assert svc.facets()["systems"][0]["system"] == "PC"
    svc.browse("", 5, rated_max="Everyone 10+")
    assert repo.last_browse[0]["rated_in"] == ["Early Childhood", "Everyone", "Everyone 10+"]
    with pytest.raises(ValueError):
        svc.browse("", 5, rated_max="R")
    assert svc.browse("", 5, family="nintendo")["filters"] == {"family": "nintendo"}
    assert svc.browse("", 5, year_min=2010, year_max=2015)["filters"] == {"year_min": 2010, "year_max": 2015}
    with pytest.raises(ValueError):
        svc.browse("", 5, year_min=2016, year_max=2015)
    with pytest.raises(ValueError):
        svc.browse("", 5, family="sega")


def test_item_detail_and_popular():
    svc = Service(FakeRepo())
    assert svc.item("i1")["title"] == "Title i1"
    with pytest.raises(NotFound):
        svc.item("nope")
    p = svc.popular(3)
    assert p["source"] == "fallback_cold_start" and [x["item_id"] for x in p["items"]] == ["hot1", "hot2", "hot3"]
    assert [x["item_id"] for x in svc.popular(2, "game")["items"]] == ["game1", "game2"]
    with pytest.raises(ValueError):
        svc.popular(2, "toys")
