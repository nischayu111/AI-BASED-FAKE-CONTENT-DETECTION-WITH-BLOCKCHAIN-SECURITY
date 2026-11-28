"""Authentication by EMAIL + password: PBKDF2-HMAC-SHA256, lockout, roles.

No verification/reset emails are sent (that would need an SMTP server); admins can reset passwords.
"""
from __future__ import annotations
import hashlib
import hmac
import re
import secrets
import time

from .db import Database

ITERATIONS = 200_000
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)+$")


class AuthError(Exception):
    pass


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def hash_password(password: str, salt: bytes | None = None):
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return dk.hex(), salt.hex()


def verify_password(password: str, password_hash: str, salt_hex: str) -> bool:
    dk, _ = hash_password(password, bytes.fromhex(salt_hex))
    return hmac.compare_digest(dk, password_hash)


def validate_new_credentials(email: str, password: str):
    email = normalize_email(email)
    if len(email) > 254 or not EMAIL_RE.match(email):
        raise AuthError("Please enter a valid email address")
    if len(password or "") < 8:
        raise AuthError("Password must be at least 8 characters")
    if password.lower() in (email, email.split("@")[0]):
        raise AuthError("Password must not be your email")


def register_user(db: Database, email: str, password: str, role: str = "user") -> int:
    validate_new_credentials(email, password)
    email = normalize_email(email)
    if db.get_user(email):
        raise AuthError("An account with this email already exists")
    h, s = hash_password(password)
    return db.create_user(email, h, s, role)


def authenticate(db: Database, email: str, password: str) -> dict:
    user = db.get_user(normalize_email(email))
    generic = AuthError("Invalid email or password")
    if not user:
        hash_password(password or "")  # equalise timing
        raise generic
    if not user["active"]:
        raise AuthError("Account disabled")
    if user["locked_until"] > time.time():
        wait = int(user["locked_until"] - time.time())
        raise AuthError(f"Too many failed attempts. Try again in {wait}s")
    if not verify_password(password or "", user["password_hash"], user["salt"]):
        db.record_login(user["id"], False)
        raise generic
    db.record_login(user["id"], True)
    return {"id": user["id"], "email": user["email"], "role": user["role"]}


def ensure_admin(db: Database, email: str, password: str | None) -> bool:
    """Create the initial admin from env vars if no admin exists. Returns True if created."""
    if db.count_admins() > 0 or not password:
        return False
    if db.get_user(normalize_email(email)):
        return False
    register_user(db, email, password, "admin")
    return True
