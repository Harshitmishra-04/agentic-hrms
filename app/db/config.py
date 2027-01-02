"""Database configuration resolution and validation.

Supports:
  - SQLite for local development (`APP_ENV=development`) and tests (`APP_ENV=test`)
  - PostgreSQL via SQLAlchemy's psycopg driver (`postgresql+psycopg://...`)

Fail-closed rules:
  - Outside `development` / `test`, `DATABASE_URL` is REQUIRED.
  - Outside `development` / `test`, SQLite URLs are rejected to prevent accidental
    fallback to ephemeral local files or CSV storage.
  - Credentials are never included in raised error messages.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

DEFAULT_DEV_SQLITE_URL = "sqlite:///./data/app.db"
NON_PRODUCTION_ENVS = frozenset({"development", "test"})


class DatabaseConfigError(ValueError):
    """Raised when database configuration is missing, invalid, or unsafe."""


@dataclass(frozen=True)
class DatabaseConfig:
    """Validated database configuration for SQLAlchemy engine creation."""

    url: str
    dialect: str
    is_sqlite: bool
    is_in_memory: bool
    connect_args: Dict[str, Any] = field(default_factory=dict)
    pool_kwargs: Dict[str, Any] = field(default_factory=dict)
    statement_timeout_ms: Optional[int] = None


def _get_app_env() -> str:
    return os.getenv("APP_ENV", "production").strip().lower()


def _redact_url(raw_url: str) -> str:
    """Return scheme/host only so credentials are never leaked in error messages."""
    try:
        parsed = urlsplit(raw_url)
        if not parsed.scheme:
            return "<unrecognized-url>"
        host = parsed.hostname or ""
        if host:
            return f"{parsed.scheme}://{host}"
        return f"{parsed.scheme}://<local>"
    except Exception:
        return "<invalid-url>"


def normalize_database_url(raw_url: str) -> str:
    """Normalize supported PostgreSQL and SQLite URLs for SQLAlchemy 2.x."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise DatabaseConfigError("DATABASE_URL must be a non-empty string.")

    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    elif url.startswith("postgresql+psycopg2://"):
        raise DatabaseConfigError(
            "Unsupported driver in DATABASE_URL; use postgresql:// or postgresql+psycopg://."
        )

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme == "sqlite":
        return url
    if scheme == "postgresql+psycopg":
        if not parsed.hostname:
            raise DatabaseConfigError(
                f"PostgreSQL DATABASE_URL is missing a hostname ({_redact_url(url)})."
            )
        return url

    raise DatabaseConfigError(
        f"Unsupported database scheme '{scheme or 'unknown'}'. "
        "Supported: sqlite, postgres://, postgresql://, postgresql+psycopg://."
    )


def get_database_config(
    database_url: Optional[str] = None,
    app_env: Optional[str] = None,
) -> DatabaseConfig:
    """Resolve and validate DatabaseConfig without opening a connection."""
    env = (app_env if app_env is not None else _get_app_env()).strip().lower()
    raw_url = database_url if database_url is not None else os.getenv("DATABASE_URL", "")
    raw_url = (raw_url or "").strip()

    if not raw_url:
        if env in NON_PRODUCTION_ENVS:
            raw_url = DEFAULT_DEV_SQLITE_URL
        else:
            raise DatabaseConfigError(
                "DATABASE_URL is required in non-development environments."
            )

    normalized = normalize_database_url(raw_url)
    is_sqlite = normalized.startswith("sqlite:")

    if is_sqlite and env not in NON_PRODUCTION_ENVS:
        raise DatabaseConfigError(
            "SQLite DATABASE_URL is not allowed outside development/test environments. "
            "Configure a PostgreSQL DATABASE_URL for production."
        )

    if is_sqlite:
        is_in_memory = normalized in {"sqlite://", "sqlite:///:memory:"} or ":memory:" in normalized
        return DatabaseConfig(
            url=normalized,
            dialect="sqlite",
            is_sqlite=True,
            is_in_memory=is_in_memory,
            connect_args={"check_same_thread": False},
            pool_kwargs={},
        )

    raw_statement_timeout = os.getenv("DB_STATEMENT_TIMEOUT_MS", "15000").strip()
    try:
        statement_timeout_ms = int(raw_statement_timeout)
    except ValueError as exc:
        raise DatabaseConfigError(
            "DB_STATEMENT_TIMEOUT_MS must be a positive integer."
        ) from exc
    if statement_timeout_ms <= 0:
        raise DatabaseConfigError(
            "DB_STATEMENT_TIMEOUT_MS must be a positive integer."
        )

    return DatabaseConfig(
        url=normalized,
        dialect="postgresql",
        is_sqlite=False,
        is_in_memory=False,
        connect_args={
            "connect_timeout": int(os.getenv("DB_CONNECT_TIMEOUT", "10")),
        },
        pool_kwargs={
            "pool_pre_ping": True,
            "pool_size": int(os.getenv("DB_POOL_SIZE", "5")),
            "max_overflow": int(os.getenv("DB_MAX_OVERFLOW", "5")),
            "pool_timeout": int(os.getenv("DB_POOL_TIMEOUT", "10")),
        },
        statement_timeout_ms=statement_timeout_ms,
    )
