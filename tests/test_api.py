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


def test_not_ready_is_503():
    app_module.app.dependency_overrides[app_module.get_service] = lambda: Service(FakeRepo(version=None))
    try:
        assert TestClient(app_module.app).get("/recommend/u1").status_code == 503
    finally:
        app_module.app.dependency_overrides.clear()
