"""Passwords and access tokens.

Passwords: scrypt from the standard library (hashlib.scrypt), a random 16-byte
salt per user, compared in constant time. Stored as
"scrypt$<n>$<r>$<p>$<salt b64>$<hash b64>" so the cost can be raised later
without breaking existing hashes.

Tokens: JWT (HS256, PyJWT) carrying the user id and an expiry. The secret comes
from the JWT_SECRET environment variable and is never stored in the repository.
"""
import base64
import hashlib
import hmac
import os
import secrets
import time

N, R, P, DKLEN = 2 ** 14, 8, 1, 32
TOKEN_TTL = 24 * 3600


class Unauthorized(Exception):
    pass


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, dklen=DKLEN)
    return f"scrypt${N}${R}${P}${_b64(salt)}${_b64(h)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, h = stored.split("$")
        if algo != "scrypt":
            return False
        expected = base64.b64decode(h)
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


# Checked against when the email is unknown, so a failed login takes the same time
# whether or not the account exists.
DUMMY_HASH = hash_password(secrets.token_hex(16))


class JWTTokens:
    def __init__(self, secret: str | None = None, ttl: int = TOKEN_TTL):
        secret = secret or os.environ.get("JWT_SECRET")
        if not secret or len(secret) < 32:
            raise RuntimeError("JWT_SECRET must be set to a random string of at least 32 characters")
        self.secret, self.ttl = secret, ttl

    def issue(self, user_id: int) -> str:
        import jwt
        now = int(time.time())
        return jwt.encode({"sub": str(user_id), "iat": now, "exp": now + self.ttl}, self.secret, algorithm="HS256")

    def user_id(self, token: str) -> int:
        import jwt
        try:
            claims = jwt.decode(token, self.secret, algorithms=["HS256"], options={"require": ["exp", "sub"]})
            return int(claims["sub"])
        except (jwt.PyJWTError, ValueError) as e:
            raise Unauthorized("invalid or expired token") from e
