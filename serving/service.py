"""Request logic, independent of the web framework and the database driver.

The FastAPI app (serving/app.py) only parses requests and calls these
functions; the database (serving/repository.py) or an in-memory fake (tests)
is passed in. That keeps the rules below testable without Postgres.
"""
import re
from dataclasses import dataclass
from typing import Protocol

from serving.auth import DUMMY_HASH, Unauthorized, hash_password, verify_password

MAX_K = 100
MAX_WISHLIST = 200
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class Repository(Protocol):
    def active_version(self) -> str | None: ...
    def recommendations(self, version: str, user_id: str, k: int) -> list[dict]: ...
    def fallback(self, version: str, k: int) -> list[dict]: ...
    def neighbors(self, version: str, item_id: str, k: int) -> list[dict] | None: ...
    def search(self, query: str, k: int) -> list[dict]: ...
    def ping(self) -> bool: ...
    # accounts and wishlists
    def create_user(self, email: str, password_hash: str) -> int | None: ...   # None if the email is taken
    def user_by_email(self, email: str) -> dict | None: ...
    def item_exists(self, item_id: str) -> bool: ...
    def wishlist(self, user_id: int) -> list[dict]: ...
    def add_to_wishlist(self, user_id: int, item_id: str) -> None: ...
    def remove_from_wishlist(self, user_id: int, item_id: str) -> bool: ...
    def wishlist_scores(self, version: str, user_id: int, k: int) -> list[dict]: ...


class Tokens(Protocol):
    def issue(self, user_id: int) -> str: ...
    def user_id(self, token: str) -> int: ...


class NotReady(Exception):
    """No active model version loaded yet."""


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def check_k(k: int) -> int:
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}")
    return k


@dataclass
class Service:
    repo: Repository
    tokens: Tokens | None = None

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

    # ---- accounts -------------------------------------------------------------------
    def signup(self, email: str, password: str) -> dict:
        email = email.strip().lower()
        if len(email) > 254 or not EMAIL.match(email):
            raise ValueError("invalid email")
        if not 8 <= len(password) <= 128:
            raise ValueError("password must be 8 to 128 characters")
        uid = self.repo.create_user(email, hash_password(password))
        if uid is None:
            raise Conflict("email already registered")
        return {"user_id": uid, "email": email}

    def login(self, email: str, password: str) -> dict:
        user = self.repo.user_by_email(email.strip().lower())
        # same work and same message whether the email is unknown or the password is wrong
        ok = verify_password(password, user["password_hash"] if user else DUMMY_HASH)
        if not (user and ok):
            raise Unauthorized("wrong email or password")
        return {"access_token": self.tokens.issue(user["id"]), "token_type": "bearer"}

    def authenticate(self, token: str) -> int:
        return self.tokens.user_id(token)

    # ---- wishlist -------------------------------------------------------------------
    def wishlist(self, user_id: int) -> dict:
        return {"items": self.repo.wishlist(user_id)}

    def add_to_wishlist(self, user_id: int, item_id: str) -> dict:
        if not self.repo.item_exists(item_id):
            raise NotFound(f"unknown item {item_id}")
        current = self.repo.wishlist(user_id)
        if item_id not in {x["item_id"] for x in current} and len(current) >= MAX_WISHLIST:
            raise ValueError(f"wishlist is full (max {MAX_WISHLIST})")
        self.repo.add_to_wishlist(user_id, item_id)              # adding twice is a no-op
        return self.wishlist(user_id)

    def remove_from_wishlist(self, user_id: int, item_id: str) -> dict:
        if not self.repo.remove_from_wishlist(user_id, item_id):
            raise NotFound(f"{item_id} is not in the wishlist")
        return self.wishlist(user_id)

    def wishlist_recommendations(self, user_id: int, k: int = 10) -> dict:
        """Items most similar to the wishlist (sum of ItemKNN neighbour scores, the same
        rule scripts/coldstart_eval.py evaluates), topped up from the fallback list.
        An empty wishlist gets the fallback list alone."""
        k = check_k(k)
        v = self._version()
        picked = {x["item_id"] for x in self.repo.wishlist(user_id)}
        items = self.repo.wishlist_scores(v, user_id, k) if picked else []
        n_scored = len(items)
        seen = picked | {x["item_id"] for x in items}
        for x in self.repo.fallback(v, k + len(seen)):
            if len(items) >= k:
                break
            if x["item_id"] not in seen:
                items.append({**x, "score": None})
                seen.add(x["item_id"])
        items = [{**x, "rank": r} for r, x in enumerate(items, 1)]
        source = ("fallback_cold_start" if n_scored == 0 else
                  "wishlist" if n_scored == len(items) else "wishlist+fallback")
        return {"model_version": v, "source": source, "wishlist_size": len(picked), "items": items}
