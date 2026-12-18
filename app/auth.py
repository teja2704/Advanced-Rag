"""Optional login with per-user document isolation.

Leave USERS empty -> single-user mode, no login (fine on localhost).
USERS="alice:secret1,bob:pbkdf2:..."  -> login required; each user only ever sees their own documents.
Generate a password hash with:  python -m app.auth hash
"""
import base64
import getpass
import hashlib
import hmac
import json
import re
import secrets
import time
from functools import lru_cache

from fastapi import HTTPException, Request

from app import config

COOKIE = "rag_session"
_NAME = re.compile(r"^(?!\.{1,2}$)[A-Za-z0-9_.-]{1,40}$")
_fails: dict[str, list[float]] = {}
MAX_FAILS, WINDOW = 5, 300


# ---------------------------------------------------------------- passwords
def _pbkdf2(password: str, salt: bytes, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations).hex()


def hash_password(password: str, iterations: int = 300_000) -> str:
    salt = secrets.token_hex(16)
    return f"pbkdf2:{iterations}:{salt}:{_pbkdf2(password, bytes.fromhex(salt), iterations)}"


def verify_password(stored: str, given: str) -> bool:
    if stored.startswith("pbkdf2:"):
        try:
            _, it, salt, digest = stored.split(":")
            return hmac.compare_digest(_pbkdf2(given, bytes.fromhex(salt), int(it)), digest)
        except ValueError:
            return False
    return hmac.compare_digest(stored.encode(), given.encode())


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return hash_password("dummy")


def users() -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in config.USERS_RAW.split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, _, pw = entry.partition(":")
        if not _NAME.match(name) or not pw:
            raise ValueError("USERS entries must look like 'name:<password hash>' (name: letters, digits, _ . -)")
        if pw.startswith("pbkdf2:"):
            parts = pw.split(":")
            try:
                assert len(parts) == 4 and int(parts[1]) > 0
                bytes.fromhex(parts[2]), bytes.fromhex(parts[3])
            except (AssertionError, ValueError):
                raise ValueError(f"The password hash for user '{name}' is malformed. "
                                 f"Regenerate it with: python -m app.auth hash {name}") from None
        elif not config.ALLOW_PLAINTEXT_PASSWORDS:
            raise ValueError(f"User '{name}' has a plain-text password, which is not allowed. Generate a hash with: "
                             f"python -m app.auth hash {name}  and paste the output into USERS "
                             f"(ALLOW_PLAINTEXT_PASSWORDS=true exists for throwaway local tests only).")
        out[name] = pw
    return out


# ---------------------------------------------------------------- tokens
@lru_cache(maxsize=1)
def _secret() -> bytes:
    if config.SECRET_KEY:
        return config.SECRET_KEY.encode()
    path = config.DATA_DIR / ".secret"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
        try:
            path.chmod(0o600)
        except OSError:
            pass
    return path.read_text().strip().encode()


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(user: str, now: float | None = None) -> str:
    payload = _b64(json.dumps({"u": user, "exp": int((now or time.time()) + config.SESSION_HOURS * 3600)}).encode())
    return payload + "." + _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())


def verify_token(token: str, now: float | None = None) -> str | None:
    try:
        payload, sig = token.split(".")
        good = hmac.new(_secret(), payload.encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(good, _unb64(sig)):
            return None
        data = json.loads(_unb64(payload))
        if data["exp"] < (now or time.time()) or data["u"] not in users():
            return None
        return data["u"]
    except Exception:
        return None


# ---------------------------------------------------------------- throttling + dependency
def check_throttle(key: str) -> None:
    recent = [t for t in _fails.get(key, []) if time.time() - t < WINDOW]
    _fails[key] = recent
    if len(recent) >= MAX_FAILS:
        raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")


def record_failure(key: str) -> None:
    _fails.setdefault(key, []).append(time.time())


def clear_failures(key: str) -> None:
    _fails.pop(key, None)


def authenticate(username: str, password: str) -> bool:
    stored = users().get(username)
    ok = verify_password(stored if stored is not None else _dummy_hash(), password)  # constant-ish time
    return ok and stored is not None


def current_user(request: Request) -> str:
    """FastAPI dependency: the logged-in user, or the default owner when login is not configured."""
    if not users():
        return config.DEFAULT_OWNER
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else request.cookies.get(COOKIE)
    user = verify_token(token) if token else None
    if not user:
        raise HTTPException(401, "Login required")
    return user


def _cli(argv: list[str]) -> int:
    if not argv or argv[0] != "hash":
        print("usage: python -m app.auth hash [username]\n  prints a USERS entry (or just the hash) for a new password")
        return 2
    user = argv[1] if len(argv) > 1 else None
    if user and not _NAME.match(user):
        print("Username may contain only letters, digits, _ . - (max 40 characters)")
        return 2
    pw = getpass.getpass("Password (min 8 characters): ")
    if len(pw) < 8:
        print("Password too short.")
        return 1
    if pw != getpass.getpass("Repeat password: "):
        print("Passwords do not match.")
        return 1
    h = hash_password(pw)
    print(f"{user}:{h}" if user else h)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_cli(sys.argv[1:]))
