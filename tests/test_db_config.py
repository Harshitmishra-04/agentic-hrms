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
