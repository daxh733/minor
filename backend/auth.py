"""
Offline user accounts + token auth.

Uses ONLY the Python standard library (no external auth deps):
  * passwords hashed with PBKDF2-HMAC-SHA256 + a per-user random salt,
  * login returns an HMAC-signed, expiring token (like a mini-JWT).

Everything is local: users live in storage/users.json, the signing key in
storage/secret.key. This gives each person a private space — one user can
never see another's files or chats.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import json
import secrets
import time
import uuid
from typing import Any, Dict, Optional

import config

_PBKDF2_ITERS = 200_000


# ------------------------------------------------------------------ signing key
def _secret() -> bytes:
    if config.SECRET_FILE.exists():
        return config.SECRET_FILE.read_bytes()
    key = secrets.token_bytes(32)
    config.SECRET_FILE.write_bytes(key)
    return key


# ------------------------------------------------------------------ user store
def _load() -> Dict[str, Any]:
    if not config.USERS_FILE.exists():
        return {}
    try:
        return json.loads(config.USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(users: Dict[str, Any]) -> None:
    config.USERS_FILE.write_text(json.dumps(users, ensure_ascii=False, indent=2),
                                 encoding="utf-8")


# ------------------------------------------------------------------ passwords
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), _PBKDF2_ITERS)
    return f"{salt}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected = stored.split("$", 1)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), _PBKDF2_ITERS)
        return hmac.compare_digest(dk.hex(), expected)
    except Exception:
        return False


# ------------------------------------------------------------------ accounts
def create_user(email: str, password: str) -> Dict[str, Any]:
    email = (email or "").strip().lower()
    if not email or "@" not in email:
        raise ValueError("Please enter a valid email address.")
    if len(password or "") < 6:
        raise ValueError("Password must be at least 6 characters.")
    users = _load()
    if email in users:
        raise ValueError("An account with this email already exists.")
    user = {
        "id": uuid.uuid4().hex[:12],
        "email": email,
        "password": hash_password(password),
        "created_at": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    users[email] = user
    _save(users)
    return {"id": user["id"], "email": user["email"]}


def authenticate(email: str, password: str) -> Optional[Dict[str, Any]]:
    email = (email or "").strip().lower()
    user = _load().get(email)
    if not user or not _verify_password(password, user["password"]):
        return None
    return {"id": user["id"], "email": user["email"]}


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    for u in _load().values():
        if u["id"] == user_id:
            return {"id": u["id"], "email": u["email"]}
    return None


# ------------------------------------------------------------------ tokens
def issue_token(user_id: str) -> str:
    exp = int(time.time()) + config.TOKEN_TTL_HOURS * 3600
    payload = f"{user_id}.{exp}"
    sig = hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()
    b = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    return f"{b}.{sig}"


def verify_token(token: str) -> Optional[str]:
    """Return the user_id if the token is valid and unexpired, else None."""
    try:
        b, sig = token.rsplit(".", 1)
        pad = "=" * (-len(b) % 4)
        payload = base64.urlsafe_b64decode(b + pad).decode()
        expected = hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        user_id, exp = payload.split(".")
        if int(exp) < int(time.time()):
            return None
        return user_id
    except Exception:
        return None
