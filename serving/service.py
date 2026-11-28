"""Request logic, independent of the web framework and the database driver.

The FastAPI app (serving/app.py) only parses requests and calls these
functions; the database (serving/repository.py) or an in-memory fake (tests)
is passed in. That keeps the rules below testable without Postgres.
"""
from dataclasses import dataclass
from typing import Protocol

MAX_K = 100


class Repository(Protocol):
    def active_version(self) -> str | None: ...
    def recommendations(self, version: str, user_id: str, k: int) -> list[dict]: ...
    def fallback(self, version: str, k: int) -> list[dict]: ...
    def neighbors(self, version: str, item_id: str, k: int) -> list[dict] | None: ...
    def search(self, query: str, k: int) -> list[dict]: ...
    def ping(self) -> bool: ...


class NotReady(Exception):
    """No active model version loaded yet."""


class NotFound(Exception):
    pass


def check_k(k: int) -> int:
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}")
    return k


@dataclass
class Service:
    repo: Repository

    def _version(self) -> str:
        v = self.repo.active_version()
        if v is None:
            raise NotReady("no active model version; run scripts/export_serving.py")
        return v

    def recommend(self, user_id: str, k: int = 10) -> dict:
        """Precomputed list for a known user; the cold-start fallback for anyone else.
        The response says which one it is, so callers can tell them apart."""
        k = check_k(k)
        v = self._version()
        items = self.repo.recommendations(v, user_id, k)
        source = "personalized"
        if not items:
            items, source = self.repo.fallback(v, k), "fallback_cold_start"
        return {"user_id": user_id, "model_version": v, "source": source, "items": items}

    def similar(self, item_id: str, k: int = 10) -> dict:
        k = check_k(k)
        v = self._version()
        items = self.repo.neighbors(v, item_id, k)
        if items is None:
            raise NotFound(f"unknown item {item_id}")
        return {"item_id": item_id, "model_version": v, "items": items}

    def search(self, q: str, k: int = 10) -> dict:
        k = check_k(k)
        q = q.strip()
        if not q:
            raise ValueError("q must not be empty")
        if len(q) > 200:
            raise ValueError("q is too long (max 200 characters)")
        return {"query": q, "items": self.repo.search(q, k)}

    def health(self) -> dict:
        db = self.repo.ping()
        v = self.repo.active_version() if db else None
        return {"status": "ok" if db and v else "degraded", "database": db, "model_version": v}
