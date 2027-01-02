"""Phase 4B tests: PostgreSQL/SQLite-backed authentication, token_version, and admin bootstrap."""

import json

import pytest
from sqlalchemy import select

from app.db import db_session, models
from app.security import auth, session
from app.security.bootstrap_admin import BootstrapAdminError, bootstrap_admin_user

TEST_SECRET = "phase-4b-test-signing-secret-at-least-32-chars!"
STRONG_PASSWORD = "Strong!Password2027"


@pytest.fixture
def auth_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("AUTH_TOKEN_TTL_SECONDS", "3600")
    auth.default_login_rate_limiter.reset()
    yield
    auth.default_login_rate_limiter.reset()


def _seed_user(
    factory,
    *,
    username: str,
    password: str,
    role: str,
    employee_id=None,
    department=None,
    is_active: bool = True,
    token_version: int = 0,
    managed_employee_ids=(),
    scheme: str = "pbkdf2_sha256",
):
    with db_session(factory) as s:
        user = models.User(
            username=username,
            password_hash=auth.hash_password(password, scheme=scheme),
            role=role,
            employee_id=employee_id,
            department=department,
            is_active=is_active,
            token_version=token_version,
        )
        s.add(user)
        s.flush()
        for emp_id in managed_employee_ids:
            s.add(models.ManagerEmployeeAssignment(manager_user_id=user.id, employee_id=emp_id))
        s.commit()
        return user.id


def test_db_login_success_and_updates_last_login_at(test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="db_hr",
        password=STRONG_PASSWORD,
        role="hr_admin",
    )

    with db_session(test_db_factory) as db:
        principal = auth.authenticate_user_db(db, "db_hr", STRONG_PASSWORD)
        db.commit()

    assert principal.username == "db_hr"
    assert principal.role == "hr_admin"
    assert principal.employee_id is None
    assert principal.token_version == 0

    with db_session(test_db_factory) as db:
        user = db.scalars(select(models.User).where(models.User.username == "db_hr")).one()
        assert user.last_login_at is not None


def test_db_login_rejects_wrong_password_unknown_and_inactive(test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="active_emp",
        password=STRONG_PASSWORD,
        role="employee",
        employee_id=1,
        is_active=True,
    )
    _seed_user(
        test_db_factory,
        username="inactive_emp",
        password=STRONG_PASSWORD,
        role="employee",
        employee_id=4,
        is_active=False,
    )

    with db_session(test_db_factory) as db:
        with pytest.raises(auth.AuthenticationError, match=auth.GENERIC_AUTH_ERROR):
            auth.authenticate_user_db(db, "active_emp", "WrongPassword!123")
        with pytest.raises(auth.AuthenticationError, match=auth.GENERIC_AUTH_ERROR):
            auth.authenticate_user_db(db, "no_such_user", STRONG_PASSWORD)
        with pytest.raises(auth.AuthenticationError, match=auth.GENERIC_AUTH_ERROR):
            auth.authenticate_user_db(db, "inactive_emp", STRONG_PASSWORD)


def test_db_login_loads_manager_employee_assignments(test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="db_mgr",
        password=STRONG_PASSWORD,
        role="manager",
        employee_id=2,
        department="Research & Development",
        managed_employee_ids=[1, 4],
    )

    with db_session(test_db_factory) as db:
        principal = auth.authenticate_user_db(db, "db_mgr", STRONG_PASSWORD)
        db.commit()

    assert principal.role == "manager"
    assert principal.employee_id == 2
    assert principal.managed_employee_ids == frozenset({1, 4})


def test_token_version_included_and_invalidated_on_increment(test_db_factory, auth_env):
    user_id = _seed_user(
        test_db_factory,
        username="ver_user",
        password=STRONG_PASSWORD,
        role="employee",
        employee_id=1,
        token_version=2,
    )

    with db_session(test_db_factory) as db:
        principal = auth.authenticate_user_db(db, "ver_user", STRONG_PASSWORD)
        token = auth.create_access_token(principal)
        decoded = auth.verify_access_token(token)
        assert decoded.token_version == 2
        verified = auth.verify_access_token_db(db, token)
        assert verified.username == "ver_user"
        assert verified.token_version == 2

    # Increment token_version in DB (simulating password change / session revocation)
    with db_session(test_db_factory) as db:
        user = db.get(models.User, user_id)
        user.token_version = 3
        db.commit()

    with db_session(test_db_factory) as db:
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token_db(db, token)


def test_token_rejected_after_user_deactivation(test_db_factory, auth_env):
    user_id = _seed_user(
        test_db_factory,
        username="deact_user",
        password=STRONG_PASSWORD,
        role="hr_admin",
    )

    with db_session(test_db_factory) as db:
        principal = auth.authenticate_user_db(db, "deact_user", STRONG_PASSWORD)
        token = auth.create_access_token(principal)
        assert auth.verify_access_token_db(db, token).username == "deact_user"

    with db_session(test_db_factory) as db:
        user = db.get(models.User, user_id)
        user.is_active = False
        db.commit()

    with db_session(test_db_factory) as db:
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token_db(db, token)


def test_verify_access_token_db_refreshes_role_and_scope_from_db(test_db_factory, auth_env):
    user_id = _seed_user(
        test_db_factory,
        username="dynamic_user",
        password=STRONG_PASSWORD,
        role="manager",
        employee_id=2,
        managed_employee_ids=[1],
    )

    with db_session(test_db_factory) as db:
        principal = auth.authenticate_user_db(db, "dynamic_user", STRONG_PASSWORD)
        token = auth.create_access_token(principal)

    # Update assignment in DB without re-issuing token
    with db_session(test_db_factory) as db:
        db.add(models.ManagerEmployeeAssignment(manager_user_id=user_id, employee_id=4))
        db.commit()

    with db_session(test_db_factory) as db:
        refreshed = auth.verify_access_token_db(db, token)
        assert refreshed.managed_employee_ids == frozenset({1, 4})


def test_db_login_rate_limiter_blocks_repeated_failures(test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="rl_user",
        password=STRONG_PASSWORD,
        role="employee",
        employee_id=1,
    )
    limiter = auth.LoginRateLimiter(max_attempts=3, window_seconds=300, lockout_seconds=300)

    with db_session(test_db_factory) as db:
        for _ in range(3):
            with pytest.raises(auth.AuthenticationError):
                auth.authenticate_user_db(db, "rl_user", "wrong-pass", rate_limiter=limiter)
        with pytest.raises(auth.RateLimitError):
            auth.authenticate_user_db(db, "rl_user", STRONG_PASSWORD, rate_limiter=limiter)


def test_token_expiry_and_tampering_still_enforced_with_db(test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="sig_user",
        password=STRONG_PASSWORD,
        role="hr_admin",
    )

    with db_session(test_db_factory) as db:
        principal = auth.authenticate_user_db(db, "sig_user", STRONG_PASSWORD)
        expired = auth.create_access_token(principal, expires_in=-5)
        with pytest.raises(auth.AuthenticationError, match="expired"):
            auth.verify_access_token_db(db, expired)

        valid = auth.create_access_token(principal)
        h, p, s = valid.split(".")
        bad_sig = ("A" if s[0] != "A" else "B") + s[1:]
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token_db(db, f"{h}.{p}.{bad_sig}")


def test_api_login_and_me_use_database_without_password_hash_leak(client, test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="api_hr",
        password=STRONG_PASSWORD,
        role="hr_admin",
    )

    resp = client.post("/auth/login", json={"username": "api_hr", "password": STRONG_PASSWORD})
    assert resp.status_code == 200
    body = resp.json()
    assert "password_hash" not in json.dumps(body)
    token = body["access_token"]

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert "password_hash" not in json.dumps(me.json())
    assert me.json()["username"] == "api_hr"
    assert me.json()["role"] == "hr_admin"


def test_bootstrap_admin_creates_hashed_active_hr_admin(test_db_factory, auth_env):
    with db_session(test_db_factory) as db:
        user = bootstrap_admin_user(
            db,
            username="first_admin",
            password=STRONG_PASSWORD,
            email="admin@example.com",
        )
        db.commit()

    assert user.username == "first_admin"
    assert user.role == "hr_admin"
    assert user.employee_id is None
    assert user.is_active is True
    assert user.must_change_password is False
    assert user.token_version == 0
    assert user.password_hash != STRONG_PASSWORD
    assert auth.verify_password(STRONG_PASSWORD, user.password_hash) is True


def test_bootstrap_admin_refuses_second_active_hr_admin(test_db_factory, auth_env):
    with db_session(test_db_factory) as db:
        bootstrap_admin_user(db, username="admin_one", password=STRONG_PASSWORD)
        db.commit()

    with db_session(test_db_factory) as db:
        with pytest.raises(BootstrapAdminError, match="already exists"):
            bootstrap_admin_user(db, username="admin_two", password=STRONG_PASSWORD)


def test_bootstrap_admin_rejects_weak_password(test_db_factory, auth_env):
    with db_session(test_db_factory) as db:
        with pytest.raises(ValueError):
            bootstrap_admin_user(db, username="weak_admin", password="short")


def test_bootstrap_admin_rolls_back_on_error(test_db_factory, auth_env):
    with db_session(test_db_factory) as db:
        with pytest.raises(BootstrapAdminError):
            # Seed a duplicate username first then fail
            db.add(
                models.User(
                    username="taken_name",
                    password_hash=auth.hash_password(STRONG_PASSWORD, scheme="pbkdf2_sha256"),
                    role="employee",
                    employee_id=1,
                    is_active=True,
                )
            )
            db.flush()
            bootstrap_admin_user(db, username="taken_name", password=STRONG_PASSWORD)

    with db_session(test_db_factory) as db:
        assert db.scalars(select(models.User).where(models.User.username == "taken_name")).first() is None


def test_auth_users_json_fallback_disabled_in_production(monkeypatch):
    users = {
        "legacy_hr": {
            "password_hash": auth.hash_password(STRONG_PASSWORD, scheme="pbkdf2_sha256"),
            "role": "hr_admin",
        }
    }
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_USERS_JSON", json.dumps(users))
    with pytest.raises(auth.AuthConfigError, match="disabled in production"):
        auth.authenticate_user("legacy_hr", STRONG_PASSWORD)


def test_streamlit_session_invalidates_revoked_db_token(test_db_factory, auth_env):
    user_id = _seed_user(
        test_db_factory,
        username="st_user",
        password=STRONG_PASSWORD,
        role="employee",
        employee_id=1,
    )
    state = {}

    with db_session(test_db_factory) as db:
        principal = session.login_session(state, "st_user", STRONG_PASSWORD, db=db)
        db.commit()
        assert principal.role == "employee"
        assert session.get_authenticated_principal(state, db=db) is not None

    with db_session(test_db_factory) as db:
        user = db.get(models.User, user_id)
        user.token_version += 1
        db.commit()

    with db_session(test_db_factory) as db:
        assert session.get_authenticated_principal(state, db=db) is None
        assert session.SESSION_TOKEN_KEY not in state


def _sign_payload_for_test(payload: dict, secret: str = TEST_SECRET) -> str:
    import hashlib
    import hmac

    header_b64 = auth._b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    payload_b64 = auth._b64url_encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{auth._b64url_encode(sig)}"


def test_missing_or_invalid_token_version_rejected(test_db_factory, auth_env):
    import time

    _seed_user(
        test_db_factory,
        username="tv_strict",
        password=STRONG_PASSWORD,
        role="hr_admin",
        token_version=0,
    )
    now = int(time.time())
    base = {
        "sub": "tv_strict",
        "role": "hr_admin",
        "employee_id": None,
        "department": None,
        "managed_employee_ids": [],
        "iat": now,
        "exp": now + 300,
        "jti": "test-jti-tv",
    }

    # Missing token_version must be rejected by both verify_access_token and verify_access_token_db
    missing_tv_tok = _sign_payload_for_test(dict(base))
    with pytest.raises(auth.AuthenticationError):
        auth.verify_access_token(missing_tv_tok)
    with db_session(test_db_factory) as db:
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token_db(db, missing_tv_tok)

    # Negative, bool, string, and None token_version values must be rejected
    for bad_tv in (-1, True, False, "0", None, 1.5):
        bad_payload = dict(base, token_version=bad_tv)
        bad_tok = _sign_payload_for_test(bad_payload)
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token(bad_tok)

    # Valid non-negative integer token_version still succeeds
    good_tok = _sign_payload_for_test(dict(base, token_version=0))
    assert auth.verify_access_token(good_tok).token_version == 0
    with db_session(test_db_factory) as db:
        assert auth.verify_access_token_db(db, good_tok).token_version == 0


def test_login_does_not_commit_last_login_at_when_token_issuance_fails(
    client, test_db_factory, monkeypatch
):
    _seed_user(
        test_db_factory,
        username="no_commit_user",
        password=STRONG_PASSWORD,
        role="hr_admin",
    )
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", "too-short")
    auth.default_login_rate_limiter.reset()

    resp = client.post(
        "/auth/login",
        json={"username": "no_commit_user", "password": STRONG_PASSWORD},
    )
    assert resp.status_code == 500

    with db_session(test_db_factory) as db:
        user = db.scalars(select(models.User).where(models.User.username == "no_commit_user")).one()
        assert user.last_login_at is None


def test_session_login_does_not_commit_last_login_at_when_secret_missing(
    test_db_factory, monkeypatch
):
    from app.db import session as db_session_mod

    _seed_user(
        test_db_factory,
        username="st_no_commit",
        password=STRONG_PASSWORD,
        role="hr_admin",
    )
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    monkeypatch.setattr(db_session_mod, "get_session_factory", lambda: test_db_factory)
    auth.default_login_rate_limiter.reset()

    state = {}
    with pytest.raises(auth.AuthConfigError):
        session.login_session(state, "st_no_commit", STRONG_PASSWORD)

    assert session.SESSION_TOKEN_KEY not in state
    with db_session(test_db_factory) as db:
        user = db.scalars(select(models.User).where(models.User.username == "st_no_commit")).one()
        assert user.last_login_at is None


def test_dummy_hash_matches_default_scheme():
    if auth.bcrypt is not None:
        assert auth._DUMMY_HASH.startswith(("$2a$", "$2b$", "$2y$"))
    else:
        assert auth._DUMMY_HASH.startswith("pbkdf2_sha256$")


def test_verify_access_token_db_rejects_deleted_user(test_db_factory, auth_env):
    user_id = _seed_user(
        test_db_factory,
        username="deleted_user",
        password=STRONG_PASSWORD,
        role="employee",
        employee_id=1,
    )
    with db_session(test_db_factory) as db:
        principal = auth.authenticate_user_db(db, "deleted_user", STRONG_PASSWORD)
        token = auth.create_access_token(principal)
        assert auth.verify_access_token_db(db, token).username == "deleted_user"

    with db_session(test_db_factory) as db:
        user = db.get(models.User, user_id)
        db.delete(user)
        db.commit()

    with db_session(test_db_factory) as db:
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token_db(db, token)


def test_role_and_employee_id_changes_take_effect_immediately(client, test_db_factory, auth_env):
    user_id = _seed_user(
        test_db_factory,
        username="role_shift_user",
        password=STRONG_PASSWORD,
        role="employee",
        employee_id=1,
    )

    resp = client.post(
        "/auth/login",
        json={"username": "role_shift_user", "password": STRONG_PASSWORD},
    )
    assert resp.status_code == 200
    headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}

    # Initially employee 1 only
    assert client.get("/auth/me", headers=headers).json()["role"] == "employee"
    assert client.get("/employees/2", headers=headers).status_code == 403

    # Update role & employee_id in DB without re-issuing token
    with db_session(test_db_factory) as db:
        user = db.get(models.User, user_id)
        user.role = "hr_admin"
        user.employee_id = 2
        db.commit()

    me = client.get("/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["role"] == "hr_admin"
    assert me.json()["employee_id"] == 2
    assert client.get("/employees/2", headers=headers).status_code == 200


@pytest.mark.skipif(auth.bcrypt is None, reason="bcrypt not installed")
def test_api_login_succeeds_with_bcrypt_password_hash(client, test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="bcrypt_hr",
        password=STRONG_PASSWORD,
        role="hr_admin",
        scheme="bcrypt",
    )

    resp = client.post(
        "/auth/login",
        json={"username": "bcrypt_hr", "password": STRONG_PASSWORD},
    )
    assert resp.status_code == 200
    assert "password_hash" not in json.dumps(resp.json())
    assert resp.json()["user"]["username"] == "bcrypt_hr"


def test_bootstrap_admin_allows_creation_when_only_inactive_admin_exists(test_db_factory, auth_env):
    _seed_user(
        test_db_factory,
        username="old_inactive_admin",
        password=STRONG_PASSWORD,
        role="hr_admin",
        is_active=False,
    )

    with db_session(test_db_factory) as db:
        created = bootstrap_admin_user(db, username="recovery_admin", password=STRONG_PASSWORD)
        db.commit()

    assert created.username == "recovery_admin"
    assert created.role == "hr_admin"
    assert created.is_active is True

    # Active admin now exists, so a second active admin is still refused
    with db_session(test_db_factory) as db:
        with pytest.raises(BootstrapAdminError, match="already exists"):
            bootstrap_admin_user(db, username="third_admin", password=STRONG_PASSWORD)


def test_login_session_operational_error_leaves_state_unauthenticated(
    test_db_factory, auth_env, monkeypatch
):
    from sqlalchemy.exc import OperationalError

    def boom(*_args, **_kwargs):
        raise OperationalError("SELECT 1", {}, Exception("connection timed out"))

    monkeypatch.setattr(session, "authenticate_user_db", boom)
    state = {}
    with db_session(test_db_factory) as db:
        with pytest.raises(OperationalError):
            session.login_session(state, "any_user", STRONG_PASSWORD, db=db)

    assert session.SESSION_TOKEN_KEY not in state


def test_frontend_avoids_duplicate_recommendations_and_rag_reload():
    src = open("frontend/app.py", encoding="utf-8").read()
    assert 'fetch_json(DEFAULT_API_URL, "/dashboard/recommendations"' not in src
    assert '_load_local_service("rag_service")' not in src
    assert 'summary.get("recommendations", {})' in src
