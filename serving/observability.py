"""Operational visibility for the API: Prometheus metrics, readiness, structured access logs,
and opt-in fault injection for alert drills.

Metrics (scraped at /metrics):
  recsys_http_requests_total{method, route, status}       counter
  recsys_http_request_duration_seconds{method, route}     histogram -> p50 / p95 / p99 in PromQL
  recsys_ready / recsys_db_up                              gauges, computed at scrape time

`route` is the route template (/recommend/{user_id}), never the raw path, so a scan of random
URLs cannot blow up the number of time series; unmatched paths are counted as "unmatched".

Several uvicorn workers each keep their own counters. Set PROMETHEUS_MULTIPROC_DIR to an empty
directory before start-up and /metrics aggregates all workers (prometheus_client multiprocess mode).

Fault injection, for drills only, is read once at start-up and is off unless set:
  FAULT_ERROR_RATE=0.3   fraction of API requests answered with HTTP 500
  FAULT_LATENCY_MS=400   extra delay added to every API request
Operational routes (/health, /live, /ready, /metrics) are never affected.
"""
import asyncio
import json
import logging
import os
import random
import time
import uuid

from prometheus_client import (CONTENT_TYPE_LATEST, REGISTRY, CollectorRegistry, Counter, Histogram,
                               generate_latest)

OPS_ROUTES = {"/health", "/live", "/ready", "/metrics"}
BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)

REQUESTS = Counter("recsys_http_requests_total", "HTTP requests handled by the API.",
                   ["method", "route", "status"])
LATENCY = Histogram("recsys_http_request_duration_seconds", "Time to handle an HTTP request.",
                    ["method", "route"], buckets=BUCKETS)

log = logging.getLogger("recsys.access")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False


class Faults:
    def __init__(self, error_rate: float = 0.0, latency_ms: float = 0.0, seed: int | None = None):
        self.error_rate, self.latency_ms = error_rate, latency_ms
        self._rng = random.Random(seed)

    @classmethod
    def from_env(cls) -> "Faults":
        return cls(float(os.environ.get("FAULT_ERROR_RATE", "0") or 0),
                   float(os.environ.get("FAULT_LATENCY_MS", "0") or 0))

    @property
    def active(self) -> bool:
        return self.error_rate > 0 or self.latency_ms > 0

    def should_fail(self) -> bool:
        return self.error_rate > 0 and self._rng.random() < self.error_rate


FAULTS = Faults.from_env()


def route_of(request) -> str:
    r = request.scope.get("route")
    return getattr(r, "path", None) or "unmatched"


def install(app) -> None:
    """Add the metrics/logging middleware to a FastAPI app."""
    from fastapi.responses import JSONResponse

    if FAULTS.active:
        log.info(json.dumps({"event": "fault_injection_enabled", "error_rate": FAULTS.error_rate,
                             "latency_ms": FAULTS.latency_ms}))

    @app.middleware("http")
    async def observe(request, call_next):
        start = time.perf_counter()
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        path = request.url.path
        injected = False
        if path not in OPS_ROUTES and FAULTS.active:
            if FAULTS.latency_ms:
                await asyncio.sleep(FAULTS.latency_ms / 1000)
            injected = FAULTS.should_fail()
        if injected:
            response = JSONResponse({"detail": "injected fault (FAULT_ERROR_RATE)"}, status_code=500)
            route = path
            for r in app.router.routes:                       # resolve the template for the label
                match, _ = r.matches(request.scope)
                if match.name == "FULL":
                    route = getattr(r, "path", path)
                    break
        else:
            try:
                response = await call_next(request)
            except Exception:                                  # an unhandled error is still a 500 to count
                log.exception("unhandled error on %s", path)
                response = JSONResponse({"detail": "internal error"}, status_code=500)
            route = route_of(request)
        elapsed = time.perf_counter() - start
        if path != "/metrics":
            REQUESTS.labels(request.method, route, str(response.status_code)).inc()
            LATENCY.labels(request.method, route).observe(elapsed)
            log.info(json.dumps({"ts": round(time.time(), 3), "request_id": rid, "method": request.method,
                                 "route": route, "status": response.status_code,
                                 "duration_ms": round(elapsed * 1000, 2), "injected_fault": injected}))
        response.headers["X-Request-ID"] = rid
        return response


def metrics_payload(health: dict) -> bytes:
    """Request metrics (all workers in multiprocess mode) plus readiness computed now."""
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        from prometheus_client import multiprocess

        base = CollectorRegistry()
        multiprocess.MultiProcessCollector(base)
    else:
        base = REGISTRY
    # computed now, outside the multiprocess value store (a Gauge() here would be written to the
    # shared files and reported once per worker pid)
    from prometheus_client.core import GaugeMetricFamily

    class _Ready:
        def collect(self):
            yield GaugeMetricFamily("recsys_ready", "1 if the API can serve: database reachable and a model "
                                    "version active.", value=1 if health.get("status") == "ok" else 0)
            yield GaugeMetricFamily("recsys_db_up", "1 if the database answered a ping.",
                                    value=1 if health.get("database") else 0)

    ready = CollectorRegistry()
    ready.register(_Ready())
    return generate_latest(base) + generate_latest(ready)


CONTENT_TYPE = CONTENT_TYPE_LATEST
