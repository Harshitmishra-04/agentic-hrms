"""Phase 4D tests: Streamlit account management & self-service UI helpers + static checks."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from app.db import db_session, models
from app.security import auth, session
from app.services import account_service
from frontend import account_ui

TEST_SECRET = "phase-4d-test-signing-secret-at-least-32-chars!"
HR_PASS = "Admin!Password2027"
MGR_PASS = "Manager!Password2027"
EMP_PASS = "Employee!Password2027"
NEW_PASS = "Updated!Password2028"


@pytest.fixture
def ui_env(test_db_factory, monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("AUTH_TOKEN_TTL_SECONDS", "3600")
    auth.default_login_rate_limiter.reset()

    with db_session(test_db_factory) as s:
        hr = models.User(
            username="hr_ui",
            email="hr@example.com",
            password_hash=auth.hash_password(HR_PASS, scheme="pbkdf2_sha256"),
            role="hr_admin",
            is_active=True,
            token_version=0,
        )
        mgr = models.User(
            username="mgr_ui",
            email="mgr@example.com",
            password_hash=auth.hash_password(MGR_PASS, scheme="pbkdf2_sha256"),
            role="manager",
            employee_id=2,
            is_active=True,
            token_version=0,
        )
        emp = models.User(
            username="emp_ui",
            email="emp@example.com",
            password_hash=auth.hash_password(EMP_PASS, scheme="pbkdf2_sha256"),
            role="employee",
            employee_id=1,
            is_active=True,
            token_version=0,
        )
        s.add_all([hr, mgr, emp])
        s.commit()
        ids = {
            "hr": auth.Principal(username="hr_ui", role="hr_admin"),
            "mgr": auth.Principal(username="mgr_ui", role="manager", employee_id=2),
            "emp": auth.Principal(username="emp_ui", role="employee", employee_id=1),
            "hr_id": hr.id,
            "mgr_id": mgr.id,
            "emp_id": emp.id,
        }

    yield ids
    auth.default_login_rate_limiter.reset()


def test_admin_ui_helpers_allow_hr_admin_and_reject_manager_employee(test_db_factory, ui_env):
    listing = account_ui.list_users_ui(ui_env["hr"], session_factory=test_db_factory)
    assert listing["total"] == 3

    for non_admin in (ui_env["mgr"], ui_env["emp"]):
        with pytest.raises(auth.AuthorizationError):
            account_ui.list_users_ui(non_admin, session_factory=test_db_factory)
        with pytest.raises(auth.AuthorizationError):
            account_ui.invite_user_ui(
                non_admin, username="nope", role="employee", session_factory=test_db_factory
            )
        with pytest.raises(auth.AuthorizationError):
            account_ui.update_user_ui(
                non_admin, ui_env["emp_id"], department="Sales", session_factory=test_db_factory
            )
        with pytest.raises(auth.AuthorizationError):
            account_ui.set_user_active_ui(
                non_admin, ui_env["emp_id"], is_active=False, session_factory=test_db_factory
            )
        with pytest.raises(auth.AuthorizationError):
            account_ui.assign_manager_employee_ui(
                non_admin,
                manager_user_id=ui_env["mgr_id"],
                employee_id=4,
                session_factory=test_db_factory,
            )
        with pytest.raises(auth.AuthorizationError):
            account_ui.request_password_reset_ui(
                non_admin, ui_env["emp_id"], session_factory=test_db_factory
            )


def test_invitation_accept_and_mismatch_and_expiry_ui(test_db_factory, ui_env):
    created = account_ui.invite_user_ui(
        ui_env["hr"],
        username="ui_invited",
        role="employee",
        employee_id=4,
        session_factory=test_db_factory,
    )
    raw_token = created["invite_token"]
    assert raw_token

    # Password confirmation mismatch
    with pytest.raises(account_service.AccountValidationError, match="do not match"):
        account_ui.accept_invitation_ui(
            token=raw_token,
            password=NEW_PASS,
            confirm_password="Different!Password1",
            session_factory=test_db_factory,
        )

    # Valid acceptance activates account
    activated = account_ui.accept_invitation_ui(
        token=raw_token,
        password=NEW_PASS,
        confirm_password=NEW_PASS,
        username="ui_invited",
        session_factory=test_db_factory,
    )
    assert activated["is_active"] is True

    # Reuse rejected
    with pytest.raises(account_service.InvalidAccountTokenError):
        account_ui.accept_invitation_ui(
            token=raw_token,
            password=NEW_PASS,
            confirm_password=NEW_PASS,
            session_factory=test_db_factory,
        )

    # Expired invite rejected
    created2 = account_ui.invite_user_ui(
        ui_env["hr"],
        username="ui_expired",
        role="employee",
        employee_id=5,
        session_factory=test_db_factory,
    )
    tok2 = created2["invite_token"]
    with db_session(test_db_factory) as db:
        row = db.scalars(
            select(models.AccountToken).where(
                models.AccountToken.token_hash == account_service.hash_token(tok2)
            )
        ).one()
        row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    with pytest.raises(account_service.InvalidAccountTokenError):
        account_ui.accept_invitation_ui(
            token=tok2,
            password=NEW_PASS,
            confirm_password=NEW_PASS,
            session_factory=test_db_factory,
        )


def test_password_reset_complete_and_confirmation_mismatch_ui(test_db_factory, ui_env):
    reset_out = account_ui.request_password_reset_ui(
        ui_env["hr"], ui_env["emp_id"], session_factory=test_db_factory
    )
    raw_reset = reset_out["reset_token"]

    with pytest.raises(account_service.AccountValidationError, match="do not match"):
        account_ui.complete_password_reset_ui(
            token=raw_reset,
            new_password=NEW_PASS,
            confirm_password="Other!Password123",
            session_factory=test_db_factory,
        )

    res = account_ui.complete_password_reset_ui(
        token=raw_reset,
        new_password=NEW_PASS,
        confirm_password=NEW_PASS,
        session_factory=test_db_factory,
    )
    assert res["status"] == "password_reset"

    # Generic error for invalid/reused token
    with pytest.raises(account_service.InvalidAccountTokenError, match="Invalid or expired reset token."):
        account_ui.complete_password_reset_ui(
            token=raw_reset,
            new_password=NEW_PASS,
            confirm_password=NEW_PASS,
            session_factory=test_db_factory,
        )


def test_password_change_clears_session_and_invalidates_token_ui(test_db_factory, ui_env):
    state = {}
    with db_session(test_db_factory) as db:
        principal = session.login_session(state, "emp_ui", EMP_PASS, db=db)
        db.commit()
    old_token = state[session.SESSION_TOKEN_KEY]
    assert old_token

    # Mismatch leaves session untouched
    with pytest.raises(account_service.AccountValidationError, match="do not match"):
        account_ui.change_password_ui(
            state,
            principal,
            current_password=EMP_PASS,
            new_password=NEW_PASS,
            confirm_password="Wrong!Confirm123",
            session_factory=test_db_factory,
        )
    assert session.SESSION_TOKEN_KEY in state

    # Valid change clears session state and revokes old JWT in DB
    out = account_ui.change_password_ui(
        state,
        principal,
        current_password=EMP_PASS,
        new_password=NEW_PASS,
        confirm_password=NEW_PASS,
        session_factory=test_db_factory,
    )
    assert out["status"] == "password_changed"
    assert session.SESSION_TOKEN_KEY not in state

    with db_session(test_db_factory) as db:
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token_db(db, old_token)


def test_safe_error_message_sanitizes_unexpected_errors():
    msg = account_ui.safe_error_message(RuntimeError("SELECT * FROM users secret-url"))
    assert msg == account_ui.GENERIC_UI_ERROR
    assert "SELECT" not in msg
    assert "secret-url" not in msg


def test_frontend_static_security_checks():
    for path in ("frontend/app.py", "frontend/account_ui.py"):
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src)

        assert "AUTH_USERS_JSON" not in src, f"AUTH_USERS_JSON reference found in {path}"
        assert "from app.db.models" not in src, f"Direct ORM import found in {path}"
        assert "select(" not in src, f"Direct SQL select() found in {path}"
        assert "update(" not in src, f"Direct SQL update() found in {path}"
        if path == "frontend/app.py":
            assert "from sqlalchemy" not in src

        # Ensure raw invite/reset tokens are never assigned into st.session_state
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
                if node.value.attr == "session_state":
                    key_src = ast.unparse(node.slice)
                    assert "invite_token" not in key_src
                    assert "reset_token" not in key_src


def test_parse_optional_employee_id_validation():
    assert account_ui.parse_optional_employee_id("") is None
    assert account_ui.parse_optional_employee_id("   ") is None
    assert account_ui.parse_optional_employee_id(None) is None
    assert account_ui.parse_optional_employee_id("42") == 42
    assert account_ui.parse_optional_employee_id(" 7 ") == 7

    for bad in ("abc", "-1", "0", "1.5", "12a"):
        with pytest.raises(
            account_service.AccountValidationError,
            match="Employee ID must be a positive integer.",
        ):
            account_ui.parse_optional_employee_id(bad)


def test_safe_error_message_handles_database_config_error_without_leak():
    from app.db.config import DatabaseConfigError

    msg = account_ui.safe_error_message(
        DatabaseConfigError("postgresql://secret-user:secret-pass@host/db")
    )
    assert msg == account_ui.DB_CONFIG_UI_ERROR
    assert "secret-user" not in msg
    assert "secret-pass" not in msg
