"""HTTP layer: status codes and validation. Needs fastapi + httpx (requirements-serving.txt)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from serving import app as app_module  # noqa: E402
from serving.service import Service  # noqa: E402
from tests.test_service import FakeRepo  # noqa: E402


@pytest.fixture
def client():
    app_module.app.dependency_overrides[app_module.get_service] = lambda: Service(FakeRepo())
    yield TestClient(app_module.app)
    app_module.app.dependency_overrides.clear()


def test_status_codes(client):
    assert client.get("/recommend/u1?k=3").json()["model_version"] == "v1"
    assert client.get("/recommend/u1?k=0").status_code == 422
    assert client.get("/similar/nope").status_code == 404
    assert client.get("/search?q=zelda").status_code == 200
    assert client.get("/search").status_code == 422
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/items/i1").json()["title"] == "Title i1"
    assert client.get("/items/nope").status_code == 404
    assert len(client.get("/popular?k=4").json()["items"]) == 4
    assert client.get("/popular?k=2&kind=game").json()["items"][0]["item_id"] == "game1"
    assert client.get("/popular?kind=toys").status_code == 422
    assert client.get("/browse?system=PC&rating_min=4").json()["filters"] == {"system": "PC", "rating_min": 4.0}
    assert client.get("/browse?kind=toy").status_code == 422 and client.get("/browse?year_min=1900").status_code == 422
    assert client.get("/facets").json()["systems"][0]["system"] == "PC"


def test_not_ready_is_503():
    app_module.app.dependency_overrides[app_module.get_service] = lambda: Service(FakeRepo(version=None))
    try:
        assert TestClient(app_module.app).get("/recommend/u1").status_code == 503
    finally:
        app_module.app.dependency_overrides.clear()


def test_auth_and_wishlist_endpoints():
    from tests.test_wishlist import AccountRepo, FakeTokens
    svc = Service(AccountRepo(), FakeTokens())                 # one instance: state kept across requests
    app_module.app.dependency_overrides[app_module.get_service] = lambda: svc
    try:
        c = TestClient(app_module.app)
        body = {"email": "a@example.com", "password": "password1"}
        assert c.post("/auth/signup", json=body).status_code == 201
        assert c.post("/auth/signup", json=body).status_code == 409
        assert c.post("/auth/login", json={**body, "password": "nope-nope"}).status_code == 401
        tok = c.post("/auth/login", json=body).json()["access_token"]
        h = {"Authorization": f"Bearer {tok}"}
        assert c.get("/me/wishlist").status_code == 401                       # no token
        assert c.get("/me/wishlist", headers={"Authorization": "Bearer bad"}).status_code == 401
        assert c.put("/me/wishlist/w1", headers=h).json()["items"] == [{"item_id": "w1"}]
        assert c.put("/me/wishlist/nope", headers=h).status_code == 404
        r = c.get("/me/recommendations?k=3", headers=h).json()
        assert [x["item_id"] for x in r["items"]][:2] == ["a", "b"]
        assert c.delete("/me/wishlist/w1", headers=h).json()["items"] == []
        assert c.delete("/me/wishlist/w1", headers=h).status_code == 404
    finally:
        app_module.app.dependency_overrides.clear()


def test_search_mode_parameter():
    from tests.test_search import OrderEmbedder, SearchRepo
    app_module.app.dependency_overrides[app_module.get_service] = lambda: Service(SearchRepo(), embedder=OrderEmbedder())
    try:
        c = TestClient(app_module.app)
        assert c.get("/search?q=zelda&mode=semantic").json()["mode"] == "semantic"
        assert c.get("/search?q=zelda&mode=fuzzy").status_code == 422
        assert c.get("/search?q=zelda").json()["mode"] == "keyword"
    finally:
        app_module.app.dependency_overrides.clear()
