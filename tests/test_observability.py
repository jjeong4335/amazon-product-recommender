"""/metrics, /live, /ready, access logs and fault injection. Needs fastapi, httpx, prometheus-client."""
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")
from fastapi.testclient import TestClient  # noqa: E402
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402

from serving import app as app_module  # noqa: E402
from serving import observability as obs  # noqa: E402
from serving.service import Service  # noqa: E402
from tests.test_service import FakeRepo  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(obs, "FAULTS", obs.Faults())
    app_module.app.dependency_overrides[app_module.get_service] = lambda: Service(FakeRepo())
    yield TestClient(app_module.app)
    app_module.app.dependency_overrides.clear()


def scrape(client) -> dict:
    out = {}
    for fam in text_string_to_metric_families(client.get("/metrics").text):
        for s in fam.samples:
            out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


def value(m, name, **labels):
    return m.get((name, tuple(sorted(labels.items()))), 0.0)


def test_requests_counted_by_route_template(client):
    before = scrape(client)
    for u in ("u1", "u2", "u3"):
        assert client.get(f"/recommend/{u}?k=3").status_code == 200
    client.get("/does/not/exist")
    after = scrape(client)
    key = dict(method="GET", route="/recommend/{user_id}", status="200")
    assert value(after, "recsys_http_requests_total", **key) - value(before, "recsys_http_requests_total", **key) == 3
    assert value(after, "recsys_http_requests_total", method="GET", route="unmatched", status="404") >= 1
    cnt = dict(method="GET", route="/recommend/{user_id}")
    assert value(after, "recsys_http_request_duration_seconds_count", **cnt) \
        - value(before, "recsys_http_request_duration_seconds_count", **cnt) == 3
    assert value(after, "recsys_ready") == 1 and value(after, "recsys_db_up") == 1
    # /metrics itself is not counted
    assert not any(k[0] == "recsys_http_requests_total" and ("route", "/metrics") in k[1] for k in after)


def test_live_and_ready(client):
    assert client.get("/live").json() == {"status": "alive"}
    assert client.get("/ready").status_code == 200
    app_module.app.dependency_overrides[app_module.get_service] = lambda: Service(FakeRepo(version=None))
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["status"] == "degraded"
    assert value(scrape(client), "recsys_ready") == 0


def test_fault_injection_errors_are_counted_and_spare_ops_routes(client, monkeypatch):
    monkeypatch.setattr(obs, "FAULTS", obs.Faults(error_rate=1.0, seed=0))
    before = scrape(client)
    r = client.get("/popular?k=3")
    assert r.status_code == 500 and "injected" in r.json()["detail"]
    assert client.get("/ready").status_code == 200 and client.get("/health").status_code == 200
    after = scrape(client)
    key = dict(method="GET", route="/popular", status="500")
    assert value(after, "recsys_http_requests_total", **key) - value(before, "recsys_http_requests_total", **key) == 1


def test_injected_latency_shows_in_histogram(client, monkeypatch):
    monkeypatch.setattr(obs, "FAULTS", obs.Faults(latency_ms=60))
    t = time.perf_counter()
    assert client.get("/popular?k=2").status_code == 200
    assert time.perf_counter() - t >= 0.06
    m = scrape(client)
    # at least one /popular request landed above the 50 ms bucket
    assert value(m, "recsys_http_request_duration_seconds_count", method="GET", route="/popular") \
        > value(m, "recsys_http_request_duration_seconds_bucket", method="GET", route="/popular", le="0.05")


def test_request_id_round_trip_and_access_log(client, caplog):
    import logging
    obs.log.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="recsys.access"):
            r = client.get("/items/i1", headers={"X-Request-ID": "abc123"})
    finally:
        obs.log.propagate = False
    assert r.headers["X-Request-ID"] == "abc123"
    import json
    line = json.loads([m for m in caplog.messages if "abc123" in m][-1])
    assert line["route"] == "/items/{item_id}" and line["status"] == 200 and line["duration_ms"] >= 0
