"""Small, dependency-free session authentication for the local HR platform."""
import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import HTTPException, Request

SESSION_COOKIE = "peopleos_session"
ROLES = {"employee", "hr_specialist", "administrator"}


def auth_enabled() -> bool:
    return len(os.getenv("AUTH_SECRET", "").strip()) >= 32


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def hash_password(password: str) -> str:
    import bcrypt
    # SHA-256 pre-hashing avoids bcrypt's 72-byte input truncation while retaining
    # bcrypt's adaptive work factor. Existing scrypt hashes remain verifiable.
    material=hashlib.sha256(password.encode("utf-8")).digest()
    return "bcrypt$"+bcrypt.hashpw(material,bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, value = encoded.split("$", 1)
        if algorithm == "bcrypt":
            import bcrypt
            return bcrypt.checkpw(hashlib.sha256(password.encode("utf-8")).digest(),value.encode("ascii"))
        if algorithm == "scrypt":
            salt, expected = value.split("$", 1)
            actual = hashlib.scrypt(password.encode("utf-8"), salt=_unb64(salt), n=2**14, r=8, p=1)
            return hmac.compare_digest(actual, _unb64(expected))
        return False
    except (ValueError, TypeError):
        return False


def make_session(user: dict) -> str:
    secret = os.getenv("AUTH_SECRET", "").encode("utf-8")
    if len(secret) < 32:
        raise HTTPException(503, "AUTH_SECRET must contain at least 32 characters before authentication can be enabled.")
    now = int(time.time())
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64(json.dumps({"sub": user["id"], "email": user["email"], "role": user["role"], "iat": now, "exp": now + 8 * 60 * 60}, separators=(",", ":")).encode())
    signing = f"{header}.{payload}".encode()
    return f"{header}.{payload}.{_b64(hmac.new(secret, signing, hashlib.sha256).digest())}"


def read_session(token: str | None) -> dict | None:
    if not token or not auth_enabled():
        return None
    try:
        header, payload, signature = token.split(".", 2)
        secret = os.getenv("AUTH_SECRET", "").encode("utf-8")
        expected = hmac.new(secret, f"{header}.{payload}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _unb64(signature)):
            return None
        data = json.loads(_unb64(payload))
        if data.get("exp", 0) <= int(time.time()) or data.get("role") not in ROLES:
            return None
        return {"id": data["sub"], "email": data["email"], "role": data["role"]}
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def current_user(request: Request) -> dict:
    user = getattr(request.state, "user", None)
    if not user:
        raise HTTPException(401, "Sign in to continue.")
    return user


def require_roles(*roles: str):
    allowed = set(roles)

    def check(request: Request):
        if not auth_enabled():
            return {"id": "demo", "email": "demo@peopleos.local", "role": "employee"}
        user = current_user(request)
        if user["role"] not in allowed:
            raise HTTPException(403, "Your account does not have permission to perform this action.")
        return user

    return check
