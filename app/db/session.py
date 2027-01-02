"""Centralized SQLAlchemy engine, session factory, and FastAPI/Streamlit helpers."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.config import DatabaseConfig, get_database_config

DATABASE_ERRORS = (SQLAlchemyError,)

_lock = threading.RLock()
_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None


def _attach_sqlite_foreign_keys_pragma(engine: Engine) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()


def _attach_postgres_statement_timeout(engine: Engine, statement_timeout_ms: int) -> None:
    """Apply `SET LOCAL statement_timeout` at the start of every PostgreSQL transaction.

    Uses a per-transaction `SET LOCAL` instead of a startup `options` parameter so
    connections remain compatible with Neon's pooled PgBouncer transaction mode.
    """
    timeout_ms = int(statement_timeout_ms)
    if timeout_ms <= 0:
        raise ValueError("statement_timeout_ms must be a positive integer.")

    @event.listens_for(engine, "begin")
    def _set_local_statement_timeout(conn) -> None:
        if conn.dialect.name == "postgresql":
            conn.exec_driver_sql(f"SET LOCAL statement_timeout = {timeout_ms}")


def create_db_engine(
    database_url: Optional[str] = None,
    app_env: Optional[str] = None,
    echo: bool = False,
) -> Engine:
    """Create a configured SQLAlchemy Engine (without replacing the global singleton)."""
    config: DatabaseConfig = get_database_config(database_url=database_url, app_env=app_env)

    kwargs = {
        "echo": echo,
        "future": True,
        "connect_args": dict(config.connect_args),
        **config.pool_kwargs,
    }
    if config.is_sqlite and config.is_in_memory:
        kwargs["poolclass"] = StaticPool

    engine = create_engine(config.url, **kwargs)
    if config.is_sqlite:
        _attach_sqlite_foreign_keys_pragma(engine)
    elif config.dialect == "postgresql" and config.statement_timeout_ms is not None:
        _attach_postgres_statement_timeout(engine, config.statement_timeout_ms)
    return engine


def get_engine() -> Engine:
    """Return the process-wide SQLAlchemy engine singleton (initialized lazily)."""
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                _engine = create_db_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the process-wide sessionmaker bound to the singleton engine."""
    global _session_factory
    if _session_factory is None:
        with _lock:
            if _session_factory is None:
                _session_factory = sessionmaker(
                    bind=get_engine(),
                    autoflush=False,
                    autocommit=False,
                    expire_on_commit=False,
                )
    return _session_factory


def reset_engine() -> None:
    """Dispose and clear cached global engine/session factory (primarily for tests)."""
    global _engine, _session_factory
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _session_factory = None


@contextmanager
def db_session(session_factory: Optional[sessionmaker[Session]] = None) -> Generator[Session, None, None]:
    """Context manager for Streamlit/CLI code with automatic rollback and cleanup."""
    factory = session_factory if session_factory is not None else get_session_factory()
    session = factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session per request."""
    with db_session() as session:
        yield session
