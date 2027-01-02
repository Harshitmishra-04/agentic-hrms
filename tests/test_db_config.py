import pytest

from app.db.config import (
    DEFAULT_DEV_SQLITE_URL,
    DatabaseConfigError,
    get_database_config,
    normalize_database_url,
)


def test_sqlite_dev_default_url():
    cfg = get_database_config(database_url="", app_env="development")
    assert cfg.is_sqlite is True
    assert cfg.dialect == "sqlite"
    assert cfg.url == DEFAULT_DEV_SQLITE_URL
    assert cfg.connect_args == {"check_same_thread": False}


def test_sqlite_in_memory_detected():
    cfg = get_database_config(database_url="sqlite:///:memory:", app_env="test")
    assert cfg.is_sqlite is True
    assert cfg.is_in_memory is True


def test_postgresql_url_normalization():
    pg1 = normalize_database_url("postgres://user:secret@db.example.com:5432/hrms")
    pg2 = normalize_database_url("postgresql://user:secret@db.example.com:5432/hrms")
    assert pg1 == "postgresql+psycopg://user:secret@db.example.com:5432/hrms"
    assert pg2 == pg1

    cfg = get_database_config(
        database_url="postgresql://user:secret@db.example.com:5432/hrms",
        app_env="production",
    )
    assert cfg.dialect == "postgresql"
    assert cfg.is_sqlite is False
    assert cfg.pool_kwargs["pool_pre_ping"] is True
    assert cfg.connect_args["connect_timeout"] >= 1


def test_missing_production_database_url_fails_safely(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(DatabaseConfigError, match="DATABASE_URL is required"):
        get_database_config()


def test_production_sqlite_fallback_rejected():
    with pytest.raises(DatabaseConfigError, match="SQLite DATABASE_URL is not allowed"):
        get_database_config(database_url="sqlite:///./data/app.db", app_env="production")

    with pytest.raises(DatabaseConfigError, match="SQLite DATABASE_URL is not allowed"):
        get_database_config(database_url="sqlite:///:memory:", app_env="staging")


def test_credentials_not_leaked_in_error_messages():
    secret = "SuperSecretPassw0rd!"
    with pytest.raises(DatabaseConfigError) as exc_info:
        normalize_database_url(f"mysql://admin:{secret}@host.example.com/db")
    assert secret not in str(exc_info.value)

    with pytest.raises(DatabaseConfigError) as exc_info2:
        normalize_database_url(f"postgresql://admin:{secret}@/nodbhost")
    assert secret not in str(exc_info2.value)


def test_postgresql_config_includes_statement_timeout(monkeypatch):
    monkeypatch.delenv("DB_STATEMENT_TIMEOUT_MS", raising=False)
    cfg = get_database_config(
        database_url="postgresql://user:pass@localhost/hrms?sslmode=require",
        app_env="production",
    )
    assert cfg.connect_args["connect_timeout"] == 10
    assert "options" not in cfg.connect_args
    assert cfg.statement_timeout_ms == 15000
    assert cfg.pool_kwargs["pool_pre_ping"] is True


def test_attach_postgres_statement_timeout_runs_set_local_on_begin():
    from sqlalchemy import event

    from app.db.session import _attach_postgres_statement_timeout

    captured_sql = []
    registered = []

    class _FakeDialect:
        name = "postgresql"

    class _FakeConn:
        dialect = _FakeDialect()

        def exec_driver_sql(self, sql):
            captured_sql.append(sql)

    orig_listens_for = event.listens_for
    try:
        def _capture_listens_for(_target, identifier):
            def _decorator(fn):
                registered.append((identifier, fn))
                return fn
            return _decorator

        event.listens_for = _capture_listens_for
        _attach_postgres_statement_timeout(object(), 15000)
    finally:
        event.listens_for = orig_listens_for

    assert len(registered) == 1
    assert registered[0][0] == "begin"
    registered[0][1](_FakeConn())
    assert captured_sql == ["SET LOCAL statement_timeout = 15000"]


def test_sqlite_engine_does_not_apply_postgres_statement_timeout(tmp_path):
    from sqlalchemy import text

    from app.db.session import create_db_engine

    cfg = get_database_config(
        database_url=f"sqlite:///{tmp_path / 'no_pg_timeout.db'}",
        app_env="test",
    )
    assert cfg.statement_timeout_ms is None

    engine = create_db_engine(
        database_url=f"sqlite:///{tmp_path / 'no_pg_timeout.db'}",
        app_env="test",
    )
    try:
        with engine.begin() as conn:
            assert conn.execute(text("SELECT 1")).scalar() == 1
    finally:
        engine.dispose()


@pytest.mark.parametrize("bad_value", ["0", "-1", "-5000", "abc", "", "15.5"])
def test_postgresql_config_rejects_invalid_statement_timeout(monkeypatch, bad_value):
    monkeypatch.setenv("DB_STATEMENT_TIMEOUT_MS", bad_value)
    with pytest.raises(DatabaseConfigError, match="positive integer"):
        get_database_config(
            database_url="postgresql://user:pass@localhost/hrms?sslmode=require",
            app_env="production",
        )


def test_cold_get_session_factory_does_not_deadlock(monkeypatch):
    import threading

    from sqlalchemy import text

    from app.db import session as db_session_mod

    db_session_mod.reset_engine()
    orig_create = db_session_mod.create_db_engine

    def _fake_create_db_engine():
        return orig_create(
            database_url="sqlite:///:memory:",
            app_env="test",
        )

    monkeypatch.setattr(db_session_mod, "create_db_engine", _fake_create_db_engine)
    result = {}
    error = {}

    def _worker():
        try:
            factory = db_session_mod.get_session_factory()
            with db_session_mod.db_session(factory) as s:
                result["value"] = s.execute(text("SELECT 1")).scalar()
        except Exception as exc:
            error["exc"] = exc

    try:
        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=2.0)
        assert not t.is_alive(), "get_session_factory() deadlocked on cold initialization"
        assert "exc" not in error, f"Unexpected error: {error.get('exc')}"
        assert result.get("value") == 1
    finally:
        db_session_mod.reset_engine()
