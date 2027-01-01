"""Server-side authentication, password hashing, signed tokens, and rate limiting.

Configuration is read strictly from environment variables (no hardcoded default
users, passwords, or signing keys):
  - APP_ENV: "production" (default) or "development"
  - AUTH_SECRET_KEY: signing secret (>= 32 chars required)
  - AUTH_TOKEN_TTL_SECONDS: token lifetime in seconds (default 3600)
  - AUTH_USERS_JSON: JSON mapping of username -> {password_hash, role, ...}
  - CORS_ALLOWED_ORIGINS: comma-separated allowed CORS origins
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

try:
    import bcrypt  # type: ignore
except ImportError:  # pragma: no cover - stdlib PBKDF2 fallback available
    bcrypt = None  # type: ignore

PBKDF2_ITERATIONS = 260_000
MIN_PBKDF2_ITERATIONS = 100_000
MIN_SECRET_LENGTH = 32
DEFAULT_TOKEN_TTL_SECONDS = 3600
GENERIC_AUTH_ERROR = "Invalid username or password."
DEFAULT_CORS_ORIGINS = ("http://localhost:8501", "http://127.0.0.1:8501")
VALID_ROLES = frozenset({"hr_admin", "manager", "employee"})
NON_PRODUCTION_ENVS = frozenset({"development", "test"})


def _loads_json_no_duplicates(raw: str) -> Any:
    """Parse JSON while rejecting duplicate object keys."""

    def _reject_duplicates(pairs: List[tuple]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key}")
            obj[key] = value
        return obj

    return json.loads(raw, object_pairs_hook=_reject_duplicates)


class AuthError(Exception):
    """Base authentication/authorization exception."""


class AuthConfigError(AuthError):
    """Raised when server-side auth configuration is missing or insecure."""


class AuthenticationError(AuthError):
    """Raised when credentials or tokens are missing, invalid, or expired (HTTP 401)."""


class AuthorizationError(AuthError):
    """Raised when an authenticated principal lacks permission (HTTP 403)."""


class RateLimitError(AuthenticationError):
    """Raised when login attempts exceed configured threshold."""


@dataclass(frozen=True)
class Principal:
    """Verified, server-side authenticated user identity."""

    username: str
    role: str
    employee_id: Optional[int] = None
    department: Optional[str] = None
    managed_employee_ids: FrozenSet[int] = field(default_factory=frozenset)
    token_version: int = 0

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "username": self.username,
            "role": self.role,
            "employee_id": self.employee_id,
            "department": self.department,
            "managed_employee_ids": sorted(self.managed_employee_ids),
        }


def validate_password_strength(password: str) -> None:
    """Enforce baseline password strength policy for newly created passwords."""
    if not isinstance(password, str) or len(password) < 12:
        raise ValueError("Password must be at least 12 characters long.")
    if not any(ch.isupper() for ch in password):
        raise ValueError("Password must include at least one uppercase letter.")
    if not any(ch.islower() for ch in password):
        raise ValueError("Password must include at least one lowercase letter.")
    if not any(ch.isdigit() for ch in password):
        raise ValueError("Password must include at least one digit.")
    if not any(not ch.isalnum() for ch in password):
        raise ValueError("Password must include at least one special character.")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def hash_password(password: str, scheme: Optional[str] = None) -> str:
    """Hash a plaintext password using bcrypt (preferred if installed) or PBKDF2-SHA256."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")

    chosen = scheme or ("bcrypt" if bcrypt is not None else "pbkdf2_sha256")
    if chosen == "bcrypt":
        if bcrypt is None:
            raise RuntimeError("bcrypt is not installed; use scheme='pbkdf2_sha256'.")
        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

    if chosen == "pbkdf2_sha256":
        salt = secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            PBKDF2_ITERATIONS,
        )
        return (
            f"pbkdf2_sha256${PBKDF2_ITERATIONS}$"
            f"{_b64url_encode(salt)}${_b64url_encode(digest)}"
        )

    raise ValueError(f"Unsupported password hash scheme: {chosen}")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt or PBKDF2-SHA256 hash."""
    if not plain_password or not password_hash or not isinstance(password_hash, str):
        return False

    try:
        if password_hash.startswith(("$2a$", "$2b$", "$2y$")):
            if bcrypt is None:
                return False
            return bool(
                bcrypt.checkpw(
                    plain_password.encode("utf-8"),
                    password_hash.encode("utf-8"),
                )
            )

        if password_hash.startswith("pbkdf2_sha256$"):
            parts = password_hash.split("$")
            if len(parts) != 4:
                return False
            iterations = int(parts[1])
            if iterations < MIN_PBKDF2_ITERATIONS:
                return False
            salt = _b64url_decode(parts[2])
            expected_digest = _b64url_decode(parts[3])
            actual_digest = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt,
                iterations,
            )
            return hmac.compare_digest(actual_digest, expected_digest)
    except (ValueError, TypeError):
        return False

    return False


# Precomputed dummy hash using the same default scheme as production passwords.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(24))


def _get_app_env() -> str:
    return os.getenv("APP_ENV", "production").strip().lower()


def get_signing_secret() -> str:
    """Load and validate AUTH_SECRET_KEY from environment (fail-closed)."""
    secret = os.getenv("AUTH_SECRET_KEY", "").strip()
    if not secret:
        raise AuthConfigError(
            "AUTH_SECRET_KEY is required and must be configured in the environment."
        )
    if len(secret) < MIN_SECRET_LENGTH and _get_app_env() not in NON_PRODUCTION_ENVS:
        raise AuthConfigError(
            f"AUTH_SECRET_KEY must be at least {MIN_SECRET_LENGTH} characters in production."
        )
    return secret


def get_token_ttl_seconds() -> int:
    raw = os.getenv("AUTH_TOKEN_TTL_SECONDS", str(DEFAULT_TOKEN_TTL_SECONDS)).strip()
    try:
        ttl = int(raw)
    except ValueError as exc:
        raise AuthConfigError("AUTH_TOKEN_TTL_SECONDS must be a positive integer.") from exc
    if ttl <= 0:
        raise AuthConfigError("AUTH_TOKEN_TTL_SECONDS must be a positive integer.")
    return ttl


def get_cors_allowed_origins() -> List[str]:
    """Return configured trusted CORS origins (never allows wildcard '*')."""
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if "*" in origins:
        raise AuthConfigError("Wildcard '*' is not allowed in CORS_ALLOWED_ORIGINS.")
    return origins or list(DEFAULT_CORS_ORIGINS)


def _load_configured_users() -> Dict[str, Dict[str, Any]]:
    """Load server-side user definitions from AUTH_USERS_JSON env variable."""
    raw = os.getenv("AUTH_USERS_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = _loads_json_no_duplicates(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise AuthConfigError("AUTH_USERS_JSON must be valid JSON without duplicate keys.") from exc
    if not isinstance(parsed, dict):
        raise AuthConfigError("AUTH_USERS_JSON must be a JSON object keyed by username.")

    users: Dict[str, Dict[str, Any]] = {}
    for username, record in parsed.items():
        if not isinstance(username, str) or not username.strip() or not isinstance(record, dict):
            continue
        role = record.get("role")
        password_hash = record.get("password_hash")
        if role not in VALID_ROLES or not isinstance(password_hash, str) or not password_hash:
            continue
        emp_id_raw = record.get("employee_id")
        employee_id: Optional[int] = None
        if isinstance(emp_id_raw, int) and not isinstance(emp_id_raw, bool) and emp_id_raw > 0:
            employee_id = emp_id_raw
        managed_raw = record.get("managed_employee_ids") or []
        managed_ids = frozenset(
            int(x)
            for x in managed_raw
            if isinstance(x, int) and not isinstance(x, bool) and x > 0
        )
        department = record.get("department")
        users[username.strip()] = {
            "password_hash": password_hash,
            "role": role,
            "employee_id": employee_id,
            "department": str(department).strip() if department else None,
            "managed_employee_ids": managed_ids,
        }
    return users


class LoginRateLimiter:
    """Thread-safe in-memory login throttle keyed by normalized username."""

    def __init__(
        self,
        max_attempts: int = 5,
        window_seconds: int = 300,
        lockout_seconds: int = 300,
    ):
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.lockout_seconds = lockout_seconds
        self._lock = threading.Lock()
        self._failures: Dict[str, List[float]] = {}
        self._locked_until: Dict[str, float] = {}

    def _key(self, username: str) -> str:
        return (username or "").strip().lower()

    def check(self, username: str) -> None:
        key = self._key(username)
        now = time.time()
        with self._lock:
            unlock_at = self._locked_until.get(key, 0.0)
            if unlock_at > now:
                raise RateLimitError("Too many failed login attempts. Please try again later.")
            if unlock_at:
                self._locked_until.pop(key, None)

    def record_failure(self, username: str) -> None:
        key = self._key(username)
        now = time.time()
        with self._lock:
            recent = [t for t in self._failures.get(key, []) if now - t < self.window_seconds]
            recent.append(now)
            if len(recent) >= self.max_attempts:
                self._locked_until[key] = now + self.lockout_seconds
                self._failures.pop(key, None)
            else:
                self._failures[key] = recent

    def record_success(self, username: str) -> None:
        key = self._key(username)
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
            self._locked_until.clear()


default_login_rate_limiter = LoginRateLimiter()


def authenticate_user(
    username: str,
    password: str,
    rate_limiter: Optional[LoginRateLimiter] = None,
    *,
    allow_legacy: bool = False,
) -> Principal:
    """Legacy AUTH_USERS_JSON authentication (restricted to non-production environments)."""
    if not allow_legacy and _get_app_env() not in NON_PRODUCTION_ENVS:
        raise AuthConfigError(
            "AUTH_USERS_JSON authentication is disabled in production; "
            "use database-backed authentication."
        )

    limiter = rate_limiter if rate_limiter is not None else default_login_rate_limiter
    if not isinstance(username, str) or not isinstance(password, str):
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    clean_user = username.strip()
    if not clean_user or not password:
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    limiter.check(clean_user)

    users = _load_configured_users()
    record = users.get(clean_user)
    if record is None:
        verify_password(password, _DUMMY_HASH)
        limiter.record_failure(clean_user)
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    if not verify_password(password, record["password_hash"]):
        limiter.record_failure(clean_user)
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    limiter.record_success(clean_user)
    return Principal(
        username=clean_user,
        role=record["role"],
        employee_id=record["employee_id"],
        department=record["department"],
        managed_employee_ids=record["managed_employee_ids"],
    )


def _load_managed_employee_ids(db: Session, user_id: int, role: str) -> FrozenSet[int]:
    if role != "manager":
        return frozenset()
    from app.db.models import ManagerEmployeeAssignment

    rows = db.scalars(
        select(ManagerEmployeeAssignment.employee_id).where(
            ManagerEmployeeAssignment.manager_user_id == user_id
        )
    ).all()
    return frozenset(int(emp_id) for emp_id in rows)


def authenticate_user_db(
    db: Session,
    username: str,
    password: str,
    rate_limiter: Optional[LoginRateLimiter] = None,
) -> Principal:
    """Authenticate credentials against the PostgreSQL/SQLite `users` table."""
    from app.db.models import User

    limiter = rate_limiter if rate_limiter is not None else default_login_rate_limiter
    if not isinstance(username, str) or not isinstance(password, str):
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    clean_user = username.strip()
    if not clean_user or not password:
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    limiter.check(clean_user)

    user = db.scalars(select(User).where(User.username == clean_user)).first()
    if user is None:
        verify_password(password, _DUMMY_HASH)
        limiter.record_failure(clean_user)
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    password_ok = verify_password(password, user.password_hash)
    if not password_ok or not user.is_active:
        limiter.record_failure(clean_user)
        raise AuthenticationError(GENERIC_AUTH_ERROR)

    user.last_login_at = datetime.now(timezone.utc)
    db.flush()
    managed_ids = _load_managed_employee_ids(db, user.id, user.role)
    limiter.record_success(clean_user)
    return Principal(
        username=user.username,
        role=user.role,
        employee_id=user.employee_id,
        department=user.department,
        managed_employee_ids=managed_ids,
        token_version=int(user.token_version),
    )


def verify_access_token_db(db: Session, token: str) -> Principal:
    """Validate token cryptographically AND against current database user state.

    Rebuilds the Principal from current DB state so role/scope changes,
    deactivations, and token_version increments take effect immediately.
    """
    from app.db.models import User

    token_principal = verify_access_token(token)
    user = db.scalars(select(User).where(User.username == token_principal.username)).first()
    if user is None or not user.is_active:
        raise AuthenticationError("Authentication token is no longer valid.")
    if int(user.token_version) != int(token_principal.token_version):
        raise AuthenticationError("Authentication token has been invalidated.")

    managed_ids = _load_managed_employee_ids(db, user.id, user.role)
    return Principal(
        username=user.username,
        role=user.role,
        employee_id=user.employee_id,
        department=user.department,
        managed_employee_ids=managed_ids,
        token_version=int(user.token_version),
    )


def create_access_token(
    principal: Principal,
    expires_in: Optional[int] = None,
) -> str:
    """Create an HS256-signed, time-limited JWT-compatible access token."""
    secret = get_signing_secret()
    ttl = expires_in if expires_in is not None else get_token_ttl_seconds()
    now = int(time.time())

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": principal.username,
        "role": principal.role,
        "employee_id": principal.employee_id,
        "department": principal.department,
        "managed_employee_ids": sorted(principal.managed_employee_ids),
        "token_version": int(principal.token_version),
        "iat": now,
        "exp": now + int(ttl),
        "jti": secrets.token_hex(16),
    }

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


def verify_access_token(token: str) -> Principal:
    """Validate token structure, signature, expiration, and claims; return Principal."""
    secret = get_signing_secret()
    if not token or not isinstance(token, str):
        raise AuthenticationError("Authentication required.")

    parts = token.strip().split(".")
    if len(parts) != 3:
        raise AuthenticationError("Invalid authentication token.")

    header_b64, payload_b64, sig_b64 = parts
    if not header_b64 or not payload_b64 or not sig_b64:
        raise AuthenticationError("Invalid authentication token.")
    try:
        header = _loads_json_no_duplicates(_b64url_decode(header_b64).decode("utf-8"))
    except Exception as exc:
        raise AuthenticationError("Invalid authentication token.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise AuthenticationError("Invalid authentication token.")
    if "typ" in header and header.get("typ") != "JWT":
        raise AuthenticationError("Invalid authentication token.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = _b64url_encode(
        hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise AuthenticationError("Invalid authentication token.")

    try:
        payload = _loads_json_no_duplicates(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise AuthenticationError("Invalid authentication token.") from exc

    if not isinstance(payload, dict):
        raise AuthenticationError("Invalid authentication token.")

    exp = payload.get("exp")
    now = int(time.time())
    if not isinstance(exp, int) or isinstance(exp, bool) or exp <= now:
        raise AuthenticationError("Authentication token has expired.")

    iat = payload.get("iat")
    if not isinstance(iat, int) or isinstance(iat, bool) or iat > now + 60:
        raise AuthenticationError("Invalid authentication token.")

    jti = payload.get("jti")
    if not isinstance(jti, str) or not jti.strip():
        raise AuthenticationError("Invalid authentication token.")

    username = payload.get("sub")
    role = payload.get("role")
    if not isinstance(username, str) or not username.strip() or role not in VALID_ROLES:
        raise AuthenticationError("Invalid authentication token.")

    emp_id_raw = payload.get("employee_id")
    if emp_id_raw is None:
        employee_id = None
    elif isinstance(emp_id_raw, int) and not isinstance(emp_id_raw, bool) and emp_id_raw > 0:
        employee_id = emp_id_raw
    else:
        raise AuthenticationError("Invalid authentication token.")

    managed_raw = payload.get("managed_employee_ids", [])
    if not isinstance(managed_raw, list):
        raise AuthenticationError("Invalid authentication token.")
    for item in managed_raw:
        if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
            raise AuthenticationError("Invalid authentication token.")
    managed_ids = frozenset(managed_raw)
    department = payload.get("department")
    if department is not None and not isinstance(department, str):
        raise AuthenticationError("Invalid authentication token.")

    if "token_version" not in payload:
        raise AuthenticationError("Invalid authentication token.")
    tv_raw = payload["token_version"]
    if not isinstance(tv_raw, int) or isinstance(tv_raw, bool) or tv_raw < 0:
        raise AuthenticationError("Invalid authentication token.")

    return Principal(
        username=username.strip(),
        role=role,
        employee_id=employee_id,
        department=department.strip() if department else None,
        managed_employee_ids=managed_ids,
        token_version=tv_raw,
    )
