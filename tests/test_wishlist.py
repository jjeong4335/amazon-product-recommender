"""Accounts, wishlist and wishlist-based recommendations, on an in-memory repository."""
import pytest

from serving.auth import JWTTokens, Unauthorized, hash_password, verify_password
from serving.service import MAX_WISHLIST, Conflict, NotFound, Service
from tests.test_service import FakeRepo


class AccountRepo(FakeRepo):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.users, self.wl = {}, {}
        self.items = {f"i{r}" for r in range(1, 31)} | {f"hot{r}" for r in range(1, 101)} | {"w1", "w2"}
        # stored neighbour lists: w1 -> a, b ; w2 -> b, c, w1
        self.nbr = {"w1": [("a", 0.5), ("b", 0.4)], "w2": [("b", 0.3), ("c", 0.2), ("w1", 0.9)]}

    def create_user(self, email, password_hash):
        if email in self.users:
            return None
        self.users[email] = {"id": len(self.users) + 1, "password_hash": password_hash}
        return self.users[email]["id"]

    def user_by_email(self, email):
        return self.users.get(email)

    def item_exists(self, item_id):
        return item_id in self.items

    def wishlist(self, user_id):
        return [{"item_id": i} for i in self.wl.get(user_id, [])]

    def add_to_wishlist(self, user_id, item_id):
        lst = self.wl.setdefault(user_id, [])
        if item_id not in lst:
            lst.append(item_id)

    def remove_from_wishlist(self, user_id, item_id):
        lst = self.wl.get(user_id, [])
        if item_id in lst:
            lst.remove(item_id)
            return True
        return False

    def wishlist_scores(self, version, user_id, k):
        picked, total, best = set(self.wl.get(user_id, [])), {}, {}
        for w in sorted(picked):
            for n, s in self.nbr.get(w, []):
                if n not in picked:
                    total[n] = total.get(n, 0) + s
                    if n not in best or s > best[n][1]:
                        best[n] = (w, s)
        ranked = sorted(total.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [{"item_id": i, "score": s, "because_id": best[i][0]} for i, s in ranked]


class FakeTokens:
    def issue(self, user_id):
        return f"token-{user_id}"

    def user_id(self, token):
        if not token.startswith("token-"):
            raise Unauthorized("invalid or expired token")
        return int(token.removeprefix("token-"))


@pytest.fixture
def svc():
    return Service(AccountRepo(), FakeTokens())


def test_password_hash_roundtrip_and_salt():
    h = hash_password("correct horse")
    assert verify_password("correct horse", h) and not verify_password("wrong", h)
    assert h != hash_password("correct horse")                 # random salt
    assert not verify_password("x", "garbage")


def test_signup_login_and_errors(svc):
    assert svc.signup(" A@Example.com ", "password1") == {"user_id": 1, "email": "a@example.com"}
    with pytest.raises(Conflict):
        svc.signup("a@example.com", "password2")
    for email, pw in [("not-an-email", "password1"), ("b@example.com", "short")]:
        with pytest.raises(ValueError):
            svc.signup(email, pw)
    tok = svc.login("a@example.com", "password1")["access_token"]
    assert svc.authenticate(tok) == 1
    for email, pw in [("a@example.com", "wrong-pass"), ("nobody@example.com", "password1")]:
        with pytest.raises(Unauthorized, match="wrong email or password"):   # same message
            svc.login(email, pw)


def test_wishlist_add_remove(svc):
    assert svc.add_to_wishlist(1, "w1")["items"] == [{"item_id": "w1"}]
    svc.add_to_wishlist(1, "w1")                                   # idempotent
    assert len(svc.wishlist(1)["items"]) == 1
    with pytest.raises(NotFound):
        svc.add_to_wishlist(1, "no-such-item")
    svc.remove_from_wishlist(1, "w1")
    with pytest.raises(NotFound):
        svc.remove_from_wishlist(1, "w1")


def test_wishlist_is_capped(svc):
    svc.repo.items |= {f"x{n}" for n in range(MAX_WISHLIST + 1)}
    for n in range(MAX_WISHLIST):
        svc.add_to_wishlist(1, f"x{n}")
    with pytest.raises(ValueError, match="full"):
        svc.add_to_wishlist(1, f"x{MAX_WISHLIST}")


def test_recommendations_sum_neighbours_and_exclude_wishlist(svc):
    svc.add_to_wishlist(1, "w1")
    svc.add_to_wishlist(1, "w2")
    r = svc.wishlist_recommendations(1, 5)
    ids = [x["item_id"] for x in r["items"]]
    # b = 0.4 + 0.3 beats a = 0.5; w1 is in the wishlist so it is not recommended
    assert ids[:3] == ["b", "a", "c"] and "w1" not in ids and "w2" not in ids
    assert ids[3:] == ["hot1", "hot2"] and r["source"] == "wishlist+fallback"
    assert [x["rank"] for x in r["items"]] == [1, 2, 3, 4, 5] and r["wishlist_size"] == 2
    assert svc.wishlist_recommendations(1, 2)["source"] == "wishlist"
    # each scored item names the saved item that contributes most; fallback items name none
    because = {x["item_id"]: (x["because"] or {}).get("item_id") for x in r["items"]}
    assert because == {"b": "w1", "a": "w1", "c": "w2", "hot1": None, "hot2": None}


def test_empty_wishlist_gets_fallback(svc):
    r = svc.wishlist_recommendations(7, 3)
    assert r["source"] == "fallback_cold_start" and [x["item_id"] for x in r["items"]] == ["hot1", "hot2", "hot3"]


def test_jwt_roundtrip_expiry_and_tampering():
    pytest.importorskip("jwt")
    t = JWTTokens("s" * 40)
    tok = t.issue(42)
    assert t.user_id(tok) == 42
    with pytest.raises(Unauthorized):
        JWTTokens("o" * 40).user_id(tok)                          # other secret
    with pytest.raises(Unauthorized):
        JWTTokens("s" * 40, ttl=-10).user_id(JWTTokens("s" * 40, ttl=-10).issue(1))   # expired
    with pytest.raises(RuntimeError):
        JWTTokens("short")
