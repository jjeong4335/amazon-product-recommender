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
SEARCH_MODES = ("keyword", "semantic", "hybrid")
TRENDING_KINDS = ("game", "hardware")
BROWSE_KINDS = ("game", "console", "accessory")
FAMILIES = ("playstation", "xbox", "nintendo", "pc", "etc")
AGE_RATINGS = ("Early Childhood", "Everyone", "Everyone 10+", "Teen", "Mature", "Adults Only")   # ESRB, youngest first
HYBRID_DEPTH, RRF_K = 50, 60
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class Repository(Protocol):
    def active_version(self) -> str | None: ...
    def recommendations(self, version: str, user_id: str, k: int) -> list[dict]: ...
    def fallback(self, version: str, k: int) -> list[dict]: ...
    def trending(self, version: str, kind: str, k: int) -> list[dict]: ...
    def neighbors(self, version: str, item_id: str, k: int) -> list[dict] | None: ...
    def search(self, query: str, k: int, any_term: bool = False) -> list[dict]: ...
    def semantic_search(self, vector: list[float], k: int) -> list[dict]: ...
    def ping(self) -> bool: ...
    def item(self, item_id: str) -> dict | None: ...
    def browse(self, filters: dict, vector: list[float] | None, k: int) -> list[dict]: ...
    def facets(self) -> dict: ...
    # accounts and wishlists
    def create_user(self, email: str, password_hash: str) -> int | None: ...   # None if the email is taken
    def user_by_email(self, email: str) -> dict | None: ...
    def item_exists(self, item_id: str) -> bool: ...
    def wishlist(self, user_id: int) -> list[dict]: ...
    def add_to_wishlist(self, user_id: int, item_id: str) -> None: ...
    def remove_from_wishlist(self, user_id: int, item_id: str) -> bool: ...
    def wishlist_scores(self, version: str, user_id: int, k: int) -> list[dict]: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Tokens(Protocol):
    def issue(self, user_id: int) -> str: ...
    def user_id(self, token: str) -> int: ...


def rrf(lists: list[list[dict]], k: int, c: int = RRF_K) -> list[dict]:
    """Reciprocal rank fusion: score = sum of 1 / (c + rank) over the lists an item is in.
    Uses ranks only, so the two lists' scores (ts_rank, cosine) need no calibration."""
    score, row = {}, {}
    for lst in lists:
        for r, x in enumerate(lst, 1):
            score[x["item_id"]] = score.get(x["item_id"], 0.0) + 1.0 / (c + r)
            row.setdefault(x["item_id"], x)
    ranked = sorted(score, key=lambda i: (-score[i], i))[:k]
    return [{**row[i], "score": score[i]} for i in ranked]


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
    embedder: Embedder | None = None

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

    def browse(self, q: str = "", k: int = 24, system: str | None = None, kind: str | None = None,
               rated: str | None = None, year_min: int | None = None, rating_min: float | None = None,
               rated_max: str | None = None, family: str | None = None, year_max: int | None = None) -> dict:
        """Search by meaning within filters, or, with no query, the most reviewed products
        that match them. Filters: platform (system), product kind, ESRB rating, released in or
        after a year, minimum Amazon star rating."""
        k = check_k(k)
        q = (q or "").strip()
        if len(q) > 200:
            raise ValueError("q is too long (max 200 characters)")
        if kind is not None and kind not in BROWSE_KINDS:
            raise ValueError(f"kind must be one of {', '.join(BROWSE_KINDS)}")
        if year_min is not None and not 1970 <= year_min <= 2030:
            raise ValueError("year_min must be between 1970 and 2030")
        if rating_min is not None and not 1 <= rating_min <= 5:
            raise ValueError("rating_min must be between 1 and 5")
        for name, v in (("system", system), ("rated", rated)):
            if v is not None and len(v) > 60:
                raise ValueError(f"{name} is too long")
        if year_max is not None and not 1970 <= year_max <= 2030:
            raise ValueError("year_max must be between 1970 and 2030")
        if year_min is not None and year_max is not None and year_min > year_max:
            raise ValueError("year_min must not be after year_max")
        if family is not None and family not in FAMILIES:
            raise ValueError(f"family must be one of {', '.join(FAMILIES)}")
        if rated_max is not None and rated_max not in AGE_RATINGS:
            raise ValueError(f"rated_max must be one of {', '.join(AGE_RATINGS)}")
        rated_in = list(AGE_RATINGS[:AGE_RATINGS.index(rated_max) + 1]) if rated_max else None
        filters = {"system": system, "family": family, "kind": kind, "rated": rated, "rated_in": rated_in,
                   "year_min": year_min, "year_max": year_max, "rating_min": rating_min}
        vector = None
        if q:
            if self.embedder is None:
                raise NotReady("semantic search is not configured")
            vector = self.embedder.embed([q])[0]
        return {"query": q, "filters": {f: v for f, v in filters.items() if v is not None},
                "items": self.repo.browse(filters, vector, k)}

    def facets(self) -> dict:
        return self.repo.facets()

    def item(self, item_id: str) -> dict:
        row = self.repo.item(item_id)
        if row is None:
            raise NotFound(f"unknown item {item_id}")
        return row

    def popular(self, k: int = 10, kind: str | None = None) -> dict:
        """Most reviewed recently, for visitors who are not signed in. kind=None is the cold-start
        list as evaluated (every product); "game" / "hardware" is the same ranking within one group."""
        k = check_k(k)
        if kind not in (None, *TRENDING_KINDS):
            raise ValueError(f"kind must be one of {', '.join(TRENDING_KINDS)}")
        v = self._version()
        items = self.repo.fallback(v, k) if kind is None else self.repo.trending(v, kind, k)
        return {"model_version": v, "source": "fallback_cold_start", "kind": kind, "items": items}

    def similar(self, item_id: str, k: int = 10) -> dict:
        k = check_k(k)
        v = self._version()
        items = self.repo.neighbors(v, item_id, k)
        if items is None:
            raise NotFound(f"unknown item {item_id}")
        return {"item_id": item_id, "model_version": v, "items": items}

    def search(self, q: str, k: int = 10, mode: str = "keyword") -> dict:
        """keyword: PostgreSQL full-text search on titles (every word must match).
        semantic: nearest titles by embedding (pgvector).
        hybrid: reciprocal rank fusion of both top-50 lists (keyword with any word matching)."""
        k = check_k(k)
        q = q.strip()
        if not q:
            raise ValueError("q must not be empty")
        if len(q) > 200:
            raise ValueError("q is too long (max 200 characters)")
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {', '.join(SEARCH_MODES)}")
        if mode == "keyword":
            items = self.repo.search(q, k)
        else:
            if self.embedder is None:
                raise NotReady("semantic search is not configured")
            vec = self.embedder.embed([q])[0]
            if mode == "semantic":
                items = self.repo.semantic_search(vec, k)
            else:
                items = rrf([self.repo.search(q, HYBRID_DEPTH, any_term=True),
                             self.repo.semantic_search(vec, HYBRID_DEPTH)], k)
        return {"query": q, "mode": mode, "items": items}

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
        saved = {x["item_id"]: x for x in self.repo.wishlist(user_id)}
        picked = set(saved)
        items = []
        for x in (self.repo.wishlist_scores(v, user_id, k) if picked else []):
            b = x.pop("because_id", None)
            items.append({**x, "because": {"item_id": b, "title": saved.get(b, {}).get("title")} if b else None})
        n_scored = len(items)
        seen = picked | {x["item_id"] for x in items}
        for x in self.repo.fallback(v, k + len(seen)):
            if len(items) >= k:
                break
            if x["item_id"] not in seen:
                items.append({**x, "score": None, "because": None})
                seen.add(x["item_id"])
        items = [{**x, "rank": r} for r, x in enumerate(items, 1)]
        source = ("fallback_cold_start" if n_scored == 0 else
                  "wishlist" if n_scored == len(items) else "wishlist+fallback")
        return {"model_version": v, "source": source, "wishlist_size": len(picked), "items": items}
