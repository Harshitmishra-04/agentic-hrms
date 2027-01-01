from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.db import create_db_engine, db_session, models

IDENTITY_TABLES = {"users", "manager_employee_assignments", "account_tokens"}


def _make_alembic_config(db_url: str) -> Config:
    ini_path = Path(__file__).resolve().parent.parent / "alembic.ini"
    cfg = Config(str(ini_path))
    cfg.attributes["database_url"] = db_url
    return cfg


@pytest.fixture
def migrated_identity_db(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    db_url = f"sqlite:///{tmp_path / 'identity_test.db'}"
    cfg = _make_alembic_config(db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(database_url=db_url, app_env="test")
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    with db_session(factory) as s:
        dept = models.Department(name="Sales")
        s.add(dept)
        s.flush()
        s.add(models.Employee(employee_id=1, department_id=dept.id, job_role="Sales Executive", age=32))
        s.add(models.Employee(employee_id=2, department_id=dept.id, job_role="Manager", age=40))
        s.commit()

    yield cfg, engine, factory
    engine.dispose()


def test_migration_0002_upgrade_downgrade_and_reupgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    db_url = f"sqlite:///{tmp_path / 'roundtrip.db'}"
    cfg = _make_alembic_config(db_url)

    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == "0002_user_accounts"

    # Upgrade to head
    command.upgrade(cfg, "head")
    eng = create_db_engine(database_url=db_url, app_env="test")
    try:
        assert IDENTITY_TABLES.issubset(set(inspect(eng).get_table_names()))
    finally:
        eng.dispose()

    # Downgrade single revision (0002 -> 0001)
    command.downgrade(cfg, "0001_initial_schema")
    eng = create_db_engine(database_url=db_url, app_env="test")
    try:
        tables = set(inspect(eng).get_table_names())
        assert IDENTITY_TABLES.isdisjoint(tables)
        assert "employees" in tables
    finally:
        eng.dispose()

    # Re-upgrade to head
    command.upgrade(cfg, "head")
    eng = create_db_engine(database_url=db_url, app_env="test")
    try:
        assert IDENTITY_TABLES.issubset(set(inspect(eng).get_table_names()))
    finally:
        eng.dispose()


def test_unique_username_and_nullable_unique_email(migrated_identity_db):
    _, _, factory = migrated_identity_db

    # Two users with NULL email are allowed
    with db_session(factory) as s:
        u1 = models.User(username="u_null1", email=None, password_hash="h1", role="employee")
        u2 = models.User(username="u_null2", email=None, password_hash="h2", role="employee")
        s.add_all([u1, u2])
        s.commit()
        assert u1.is_active is False
        assert u1.must_change_password is False
        assert u1.token_version == 0

    # Duplicate username rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.User(username="u_null1", email="a@example.com", password_hash="h3", role="employee"))
            s.commit()

    # Duplicate non-null email rejected
    with db_session(factory) as s:
        s.add(models.User(username="u_mail1", email="dup@example.com", password_hash="h4", role="employee"))
        s.commit()
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.User(username="u_mail2", email="dup@example.com", password_hash="h5", role="employee"))
            s.commit()


def test_user_role_and_token_version_constraints(migrated_identity_db):
    _, _, factory = migrated_identity_db

    # All 3 valid roles succeed
    with db_session(factory) as s:
        for role in ("hr_admin", "manager", "employee"):
            s.add(models.User(username=f"user_{role}", password_hash="h", role=role))
        s.commit()

    # Invalid role rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.User(username="bad_role", password_hash="h", role="superadmin"))
            s.commit()

    # Negative token_version rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.User(username="bad_ver", password_hash="h", role="employee", token_version=-1))
            s.commit()


def test_employee_fk_integrity_and_manager_assignments(migrated_identity_db):
    _, _, factory = migrated_identity_db

    # Invalid employee_id FK rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.User(username="orphan_emp", password_hash="h", role="employee", employee_id=99999))
            s.commit()

    # Valid assignment succeeds, duplicate pair rejected
    with db_session(factory) as s:
        mgr = models.User(username="mgr1", password_hash="h", role="manager", employee_id=2)
        s.add(mgr)
        s.flush()
        s.add(models.ManagerEmployeeAssignment(manager_user_id=mgr.id, employee_id=1))
        s.commit()
        mgr_id = mgr.id

    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.ManagerEmployeeAssignment(manager_user_id=mgr_id, employee_id=1))
            s.commit()

    # Invalid employee_id in assignment rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.ManagerEmployeeAssignment(manager_user_id=mgr_id, employee_id=99999))
            s.commit()


def test_unique_nullable_employee_id_mapping(migrated_identity_db):
    _, _, factory = migrated_identity_db

    # Multiple users with employee_id=NULL are allowed (e.g., non-employee hr_admin accounts)
    with db_session(factory) as s:
        s.add(models.User(username="admin_null_1", password_hash="h1", role="hr_admin", employee_id=None))
        s.add(models.User(username="admin_null_2", password_hash="h2", role="hr_admin", employee_id=None))
        # Different non-null employee_ids can belong to different users
        s.add(models.User(username="emp_user_1", password_hash="h3", role="employee", employee_id=1))
        s.add(models.User(username="emp_user_2", password_hash="h4", role="manager", employee_id=2))
        s.commit()

    # Duplicate non-null employee_id rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.User(username="emp_dup_1", password_hash="h5", role="employee", employee_id=1))
            s.commit()


def test_account_token_hash_uniqueness_and_purpose_constraints(migrated_identity_db):
    _, _, factory = migrated_identity_db
    expires = datetime.now(timezone.utc) + timedelta(hours=24)

    with db_session(factory) as s:
        u = models.User(username="tok_user", password_hash="h", role="employee")
        s.add(u)
        s.flush()
        s.add(models.AccountToken(token_hash="sha256_hash_1", user_id=u.id, purpose="invite", expires_at=expires))
        s.add(models.AccountToken(token_hash="sha256_hash_2", user_id=u.id, purpose="reset", expires_at=expires))
        s.commit()
        uid = u.id

    # Duplicate token_hash rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.AccountToken(token_hash="sha256_hash_1", user_id=uid, purpose="reset", expires_at=expires))
            s.commit()

    # Invalid purpose rejected
    with pytest.raises(IntegrityError):
        with db_session(factory) as s:
            s.add(models.AccountToken(token_hash="sha256_hash_3", user_id=uid, purpose="oauth", expires_at=expires))
            s.commit()


def test_user_deletion_cascades_assignments_and_tokens(migrated_identity_db):
    _, _, factory = migrated_identity_db
    expires = datetime.now(timezone.utc) + timedelta(hours=24)

    with db_session(factory) as s:
        mgr = models.User(username="del_mgr", password_hash="h", role="manager", employee_id=2)
        s.add(mgr)
        s.flush()
        s.add(models.ManagerEmployeeAssignment(manager_user_id=mgr.id, employee_id=1))
        s.add(models.AccountToken(token_hash="del_tok_hash", user_id=mgr.id, purpose="invite", expires_at=expires))
        s.commit()
        mgr_id = mgr.id

    with db_session(factory) as s:
        user = s.get(models.User, mgr_id)
        s.delete(user)
        s.commit()

    with db_session(factory) as s:
        assert s.query(models.User).filter_by(id=mgr_id).count() == 0
        assert s.query(models.ManagerEmployeeAssignment).filter_by(manager_user_id=mgr_id).count() == 0
        assert s.query(models.AccountToken).filter_by(user_id=mgr_id).count() == 0
        # Employee records must remain completely untouched
        assert s.query(models.Employee).count() == 2
