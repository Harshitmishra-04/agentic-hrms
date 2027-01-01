"""Phase 4C tests: Account management APIs, invitations, password change/reset, and token safety."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from app.db import db_session, models
from app.security import auth
from app.services import account_service

TEST_SECRET = "phase-4c-test-signing-secret-at-least-32-chars!"
HR_PASS = "Admin!Password2027"
MGR_PASS = "Manager!Password2027"
EMP_PASS = "Employee!Password2027"
NEW_PASS = "Updated!Password2028"


@pytest.fixture
def account_env(client, test_db_factory, monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("AUTH_TOKEN_TTL_SECONDS", "3600")
    auth.default_login_rate_limiter.reset()

    with db_session(test_db_factory) as s:
        hr = models.User(
            username="hr_boss",
            email="hr@example.com",
            password_hash=auth.hash_password(HR_PASS, scheme="pbkdf2_sha256"),
            role="hr_admin",
            is_active=True,
            token_version=0,
        )
        mgr = models.User(
            username="mgr_one",
            email="mgr@example.com",
            password_hash=auth.hash_password(MGR_PASS, scheme="pbkdf2_sha256"),
            role="manager",
            employee_id=2,
            department="Research & Development",
            is_active=True,
            token_version=0,
        )
        emp = models.User(
            username="emp_one",
            email="emp@example.com",
            password_hash=auth.hash_password(EMP_PASS, scheme="pbkdf2_sha256"),
            role="employee",
            employee_id=1,
            department="Sales",
            is_active=True,
            token_version=0,
        )
        s.add_all([hr, mgr, emp])
        s.flush()
        s.add(models.ManagerEmployeeAssignment(manager_user_id=mgr.id, employee_id=1))
        s.commit()
        ids = {"hr_id": hr.id, "mgr_id": mgr.id, "emp_id": emp.id}

    yield ids
    auth.default_login_rate_limiter.reset()


def _login(client, username: str, password: str) -> dict:
    resp = client.post("/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _assert_no_sensitive_fields(data) -> None:
    text = json.dumps(data)
    assert "password_hash" not in text
    assert "token_hash" not in text


def test_admin_endpoints_reject_manager_and_employee(client, account_env):
    mgr_headers = _login(client, "mgr_one", MGR_PASS)
    emp_headers = _login(client, "emp_one", EMP_PASS)

    for headers in (mgr_headers, emp_headers):
        assert client.get("/admin/users", headers=headers).status_code == 403
        assert client.get(f"/admin/users/{account_env['emp_id']}", headers=headers).status_code == 403
        assert client.post(
            "/admin/users/invite",
            json={"username": "blocked_user", "role": "employee"},
            headers=headers,
        ).status_code == 403
        assert client.patch(
            f"/admin/users/{account_env['emp_id']}",
            json={"department": "Sales"},
            headers=headers,
        ).status_code == 403
        assert client.post(
            f"/admin/users/{account_env['emp_id']}/deactivate",
            headers=headers,
        ).status_code == 403
        assert client.post(
            f"/admin/users/{account_env['mgr_id']}/assignments",
            json={"employee_id": 4},
            headers=headers,
        ).status_code == 403
        assert client.post(
            f"/admin/users/{account_env['emp_id']}/password-reset",
            headers=headers,
        ).status_code == 403


def test_admin_list_and_get_users_safe_serialization_and_pagination(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)

    resp = client.get("/admin/users?limit=2&offset=0", headers=hr_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert len(body["items"]) == 2
    _assert_no_sensitive_fields(body)

    detail = client.get(f"/admin/users/{account_env['mgr_id']}", headers=hr_headers)
    assert detail.status_code == 200
    assert detail.json()["managed_employee_ids"] == [1]
    _assert_no_sensitive_fields(detail.json())


def test_invite_validation_blocks_hr_admin_duplicates_and_bad_employee(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)

    # Cannot create hr_admin via ordinary invitation
    assert client.post(
        "/admin/users/invite",
        json={"username": "sneaky_admin", "role": "hr_admin"},
        headers=hr_headers,
    ).status_code == 400

    # Duplicate username
    assert client.post(
        "/admin/users/invite",
        json={"username": "emp_one", "role": "employee"},
        headers=hr_headers,
    ).status_code == 409

    # Duplicate email
    assert client.post(
        "/admin/users/invite",
        json={"username": "new_user", "role": "employee", "email": "EMP@example.com"},
        headers=hr_headers,
    ).status_code == 409

    # Non-existent employee_id
    assert client.post(
        "/admin/users/invite",
        json={"username": "bad_emp", "role": "employee", "employee_id": 99999},
        headers=hr_headers,
    ).status_code == 400

    # Employee already linked to another user
    assert client.post(
        "/admin/users/invite",
        json={"username": "dup_emp", "role": "employee", "employee_id": 1},
        headers=hr_headers,
    ).status_code == 409


def test_invitation_full_lifecycle_hash_only_and_single_use(client, test_db_factory, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)

    inv = client.post(
        "/admin/users/invite",
        json={
            "username": "invited_emp",
            "role": "employee",
            "email": "invited@example.com",
            "employee_id": 4,
            "department": "Research & Development",
        },
        headers=hr_headers,
    )
    assert inv.status_code == 201
    inv_body = inv.json()
    raw_token = inv_body["invite_token"]
    assert raw_token
    assert inv_body["user"]["is_active"] is False
    _assert_no_sensitive_fields(inv_body["user"])

    # Only SHA-256 hash is stored in DB, never raw token
    with db_session(test_db_factory) as db:
        tok_row = db.scalars(
            select(models.AccountToken).where(
                models.AccountToken.user_id == inv_body["user"]["id"]
            )
        ).one()
        assert tok_row.purpose == "invite"
        assert tok_row.token_hash != raw_token
        assert tok_row.token_hash == account_service.hash_token(raw_token)
        assert tok_row.used_at is None

    # User listing never exposes raw token
    listing = client.get("/admin/users", headers=hr_headers).text
    assert raw_token not in listing

    # Cannot login before accepting invitation
    assert client.post(
        "/auth/login",
        json={"username": "invited_emp", "password": NEW_PASS},
    ).status_code == 401

    # Accepting invitation activates account and sets password
    acc = client.post(
        "/auth/invitations/accept",
        json={"token": raw_token, "password": NEW_PASS, "username": "invited_emp"},
    )
    assert acc.status_code == 200
    assert acc.json()["is_active"] is True
    _assert_no_sensitive_fields(acc.json())

    # Can now log in
    new_headers = _login(client, "invited_emp", NEW_PASS)
    assert client.get("/auth/me", headers=new_headers).status_code == 200

    # Reusing the invitation token is rejected
    reuse = client.post(
        "/auth/invitations/accept",
        json={"token": raw_token, "password": NEW_PASS},
    )
    assert reuse.status_code == 400


def test_expired_and_invalid_invitation_tokens_rejected(client, test_db_factory, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)

    inv = client.post(
        "/admin/users/invite",
        json={"username": "exp_invite", "role": "employee", "employee_id": 5},
        headers=hr_headers,
    )
    raw_token = inv.json()["invite_token"]
    token_hash = account_service.hash_token(raw_token)

    # Backdate expires_at to simulate expiry
    with db_session(test_db_factory) as db:
        tok = db.scalars(
            select(models.AccountToken).where(models.AccountToken.token_hash == token_hash)
        ).one()
        tok.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
        db.commit()

    assert client.post(
        "/auth/invitations/accept",
        json={"token": raw_token, "password": NEW_PASS},
    ).status_code == 400

    assert client.post(
        "/auth/invitations/accept",
        json={"token": "completely-invalid-token", "password": NEW_PASS},
    ).status_code == 400


def test_password_change_invalidates_existing_tokens(client, account_env):
    old_headers = _login(client, "emp_one", EMP_PASS)

    # Wrong current password rejected
    bad = client.post(
        "/auth/password/change",
        json={"current_password": "Wrong!Password1", "new_password": NEW_PASS},
        headers=old_headers,
    )
    assert bad.status_code == 401

    # Valid change succeeds and invalidates old token immediately
    ok = client.post(
        "/auth/password/change",
        json={"current_password": EMP_PASS, "new_password": NEW_PASS},
        headers=old_headers,
    )
    assert ok.status_code == 200
    assert ok.json()["reauthentication_required"] is True

    # Old JWT is now revoked
    assert client.get("/auth/me", headers=old_headers).status_code == 401

    # Old password fails, new password works
    assert client.post(
        "/auth/login",
        json={"username": "emp_one", "password": EMP_PASS},
    ).status_code == 401
    new_headers = _login(client, "emp_one", NEW_PASS)
    assert client.get("/auth/me", headers=new_headers).status_code == 200


def test_password_reset_lifecycle_expiry_reuse_and_token_version(
    client, test_db_factory, account_env
):
    hr_headers = _login(client, "hr_boss", HR_PASS)
    old_emp_headers = _login(client, "emp_one", EMP_PASS)

    reset_req = client.post(
        f"/admin/users/{account_env['emp_id']}/password-reset",
        json={"expires_in_hours": 1},
        headers=hr_headers,
    )
    assert reset_req.status_code == 201
    raw_reset = reset_req.json()["reset_token"]
    assert raw_reset

    # Verify stored hashed with purpose='reset'
    with db_session(test_db_factory) as db:
        tok_row = db.scalars(
            select(models.AccountToken).where(
                models.AccountToken.token_hash == account_service.hash_token(raw_reset)
            )
        ).one()
        assert tok_row.purpose == "reset"

    # Complete reset
    done = client.post(
        "/auth/password/reset/complete",
        json={"token": raw_reset, "new_password": NEW_PASS},
    )
    assert done.status_code == 200

    # Existing JWT invalidated immediately
    assert client.get("/auth/me", headers=old_emp_headers).status_code == 401

    # Reuse rejected
    assert client.post(
        "/auth/password/reset/complete",
        json={"token": raw_reset, "new_password": "Another!Password2029"},
    ).status_code == 400

    # Invalid token gives generic error without leaking account existence
    unknown = client.post(
        "/auth/password/reset/complete",
        json={"token": "no-such-reset-token", "new_password": NEW_PASS},
    )
    assert unknown.status_code == 400
    assert unknown.json()["detail"] == "Invalid or expired reset token."

    # Login with new password works
    new_headers = _login(client, "emp_one", NEW_PASS)
    assert client.get("/auth/me", headers=new_headers).status_code == 200

    # Expired reset token rejected
    reset_req2 = client.post(
        f"/admin/users/{account_env['emp_id']}/password-reset",
        headers=hr_headers,
    )
    raw_reset2 = reset_req2.json()["reset_token"]
    with db_session(test_db_factory) as db:
        tok = db.scalars(
            select(models.AccountToken).where(
                models.AccountToken.token_hash == account_service.hash_token(raw_reset2)
            )
        ).one()
        tok.expires_at = datetime.now(timezone.utc) - timedelta(seconds=10)
        db.commit()
    assert client.post(
        "/auth/password/reset/complete",
        json={"token": raw_reset2, "new_password": "Another!Password2029"},
    ).status_code == 400


def test_concurrent_double_token_redemption_only_succeeds_once(
    test_db_factory, account_env
):
    hr_principal = auth.Principal(username="hr_boss", role="hr_admin")
    with db_session(test_db_factory) as db:
        res = account_service.request_password_reset_db(
            db, hr_principal, account_env["emp_id"]
        )
        raw_token = res["reset_token"]
        db.commit()

    barrier = threading.Barrier(2)
    results = []
    lock = threading.Lock()

    def worker(idx: int):
        try:
            with db_session(test_db_factory) as db:
                barrier.wait()
                out = account_service.complete_password_reset_db(
                    db,
                    token=raw_token,
                    new_password=f"RaceWin!Password202{idx}",
                )
                db.commit()
                with lock:
                    results.append(("ok", out["status"]))
        except Exception as exc:
            with lock:
                results.append(("err", type(exc).__name__))

    t1 = threading.Thread(target=worker, args=(7,))
    t2 = threading.Thread(target=worker, args=(8,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    statuses = sorted(r[0] for r in results)
    assert statuses == ["err", "ok"]


def test_admin_update_activate_deactivate_and_self_deactivate_blocked(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)
    emp_headers = _login(client, "emp_one", EMP_PASS)

    # Cannot deactivate self
    assert client.post(
        f"/admin/users/{account_env['hr_id']}/deactivate",
        headers=hr_headers,
    ).status_code == 400

    # Role cannot be modified via PATCH (extra='forbid')
    assert client.patch(
        f"/admin/users/{account_env['emp_id']}",
        json={"role": "hr_admin"},
        headers=hr_headers,
    ).status_code == 400

    # Deactivating revokes active token immediately
    deact = client.post(
        f"/admin/users/{account_env['emp_id']}/deactivate",
        headers=hr_headers,
    )
    assert deact.status_code == 200
    assert deact.json()["is_active"] is False
    assert client.get("/auth/me", headers=emp_headers).status_code == 401

    # Re-activate allows fresh login
    act = client.post(
        f"/admin/users/{account_env['emp_id']}/activate",
        headers=hr_headers,
    )
    assert act.status_code == 200
    assert act.json()["is_active"] is True
    assert client.get("/auth/me", headers=_login(client, "emp_one", EMP_PASS)).status_code == 200


def test_manager_assignments_add_remove_and_immediate_scope_effect(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)
    mgr_headers = _login(client, "mgr_one", MGR_PASS)

    # Initially employee 4 is NOT in mgr_one's scope
    assert client.get("/employees/4", headers=mgr_headers).status_code == 403

    # Assign employee 4 to mgr_one
    add_resp = client.post(
        f"/admin/users/{account_env['mgr_id']}/assignments",
        json={"employee_id": 4},
        headers=hr_headers,
    )
    assert add_resp.status_code == 201
    assert add_resp.json()["managed_employee_ids"] == [1, 4]

    # Duplicate assignment returns 409
    assert client.post(
        f"/admin/users/{account_env['mgr_id']}/assignments",
        json={"employee_id": 4},
        headers=hr_headers,
    ).status_code == 409

    # Immediately accessible without re-login
    assert client.get("/employees/4", headers=mgr_headers).status_code == 200

    # Remove employee 4
    rm_resp = client.delete(
        f"/admin/users/{account_env['mgr_id']}/assignments/4",
        headers=hr_headers,
    )
    assert rm_resp.status_code == 200
    assert rm_resp.json()["managed_employee_ids"] == [1]

    # Immediately revoked without re-login
    assert client.get("/employees/4", headers=mgr_headers).status_code == 403


# ---------------------------------------------------------------------------
# Phase 4C security review regression tests
# ---------------------------------------------------------------------------


def test_patch_deactivation_increments_token_version_and_revokes_jwt(
    client, test_db_factory, account_env
):
    emp_headers = _login(client, "emp_one", EMP_PASS)
    hr_headers = _login(client, "hr_boss", HR_PASS)

    with db_session(test_db_factory) as db:
        before_version = db.get(models.User, account_env["emp_id"]).token_version

    resp = client.patch(
        f"/admin/users/{account_env['emp_id']}",
        json={"is_active": False},
        headers=hr_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["is_active"] is False

    with db_session(test_db_factory) as db:
        after_version = db.get(models.User, account_env["emp_id"]).token_version
    assert after_version == before_version + 1

    # Active JWT is immediately revoked
    assert client.get("/auth/me", headers=emp_headers).status_code == 401


def test_last_active_hr_admin_cannot_be_deactivated(test_db_factory, account_env):
    # Direct service call attempting to deactivate the sole active hr_admin
    # (bypassing self-deactivation check with a distinct principal username)
    other_principal = auth.Principal(username="external_caller", role="hr_admin")
    with db_session(test_db_factory) as db:
        with pytest.raises(account_service.AccountValidationError, match="last active hr_admin"):
            account_service.update_user_db(
                db, other_principal, account_env["hr_id"], is_active=False
            )


def test_hr_admin_can_be_deactivated_when_another_active_admin_exists(
    client, test_db_factory, account_env
):
    with db_session(test_db_factory) as db:
        second_hr = models.User(
            username="hr_two",
            email="hr2@example.com",
            password_hash=auth.hash_password(HR_PASS, scheme="pbkdf2_sha256"),
            role="hr_admin",
            is_active=True,
            token_version=0,
        )
        db.add(second_hr)
        db.commit()
        second_hr_id = second_hr.id

    hr1_headers = _login(client, "hr_boss", HR_PASS)
    hr2_headers = _login(client, "hr_two", HR_PASS)

    # First admin can deactivate second admin while first remains active
    resp = client.post(
        f"/admin/users/{second_hr_id}/deactivate",
        headers=hr1_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["is_active"] is False
    assert client.get("/auth/me", headers=hr2_headers).status_code == 401


def test_concurrent_mutual_hr_admin_deactivation_keeps_one_active(
    test_db_factory, account_env
):
    with db_session(test_db_factory) as db:
        second_hr = models.User(
            username="hr_two",
            email="hr2@example.com",
            password_hash=auth.hash_password(HR_PASS, scheme="pbkdf2_sha256"),
            role="hr_admin",
            is_active=True,
            token_version=0,
        )
        db.add(second_hr)
        db.commit()
        hr1_id = account_env["hr_id"]
        hr2_id = second_hr.id

    p1 = auth.Principal(username="hr_boss", role="hr_admin")
    p2 = auth.Principal(username="hr_two", role="hr_admin")
    barrier = threading.Barrier(2)
    results = []
    lock = threading.Lock()

    def worker(principal, target_id):
        try:
            with db_session(test_db_factory) as db:
                barrier.wait()
                account_service.update_user_db(db, principal, target_id, is_active=False)
                db.commit()
                with lock:
                    results.append("ok")
        except Exception as exc:
            with lock:
                results.append(f"err:{type(exc).__name__}")

    t1 = threading.Thread(target=worker, args=(p1, hr2_id))
    t2 = threading.Thread(target=worker, args=(p2, hr1_id))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # At most one deactivation can succeed; at least one active hr_admin MUST remain
    assert results.count("ok") <= 1
    with db_session(test_db_factory) as db:
        active_admins = (
            db.scalars(
                select(models.User).where(
                    models.User.role == "hr_admin",
                    models.User.is_active.is_(True),
                )
            ).all()
        )
        assert len(active_admins) >= 1


def test_invitation_username_mismatch_does_not_consume_token(
    client, test_db_factory, account_env
):
    hr_headers = _login(client, "hr_boss", HR_PASS)
    inv = client.post(
        "/admin/users/invite",
        json={"username": "right_user", "role": "employee", "employee_id": 4},
        headers=hr_headers,
    )
    raw_token = inv.json()["invite_token"]

    # Direct service call with mismatched username WITHOUT rolling back:
    # token must remain unused!
    with db_session(test_db_factory) as db:
        with pytest.raises(account_service.InvalidAccountTokenError):
            account_service.accept_invitation_db(
                db, token=raw_token, password=NEW_PASS, username="wrong_user"
            )
        db.commit()

    with db_session(test_db_factory) as db:
        tok_row = db.scalars(
            select(models.AccountToken).where(
                models.AccountToken.token_hash == account_service.hash_token(raw_token)
            )
        ).one()
        assert tok_row.used_at is None

    # Subsequent acceptance with the correct username succeeds
    ok = client.post(
        "/auth/invitations/accept",
        json={"token": raw_token, "password": NEW_PASS, "username": "right_user"},
    )
    assert ok.status_code == 200
    assert ok.json()["is_active"] is True


def test_token_purpose_mismatch_rejected(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)

    inv_tok = client.post(
        "/admin/users/invite",
        json={"username": "purpose_inv", "role": "employee", "employee_id": 5},
        headers=hr_headers,
    ).json()["invite_token"]
    reset_tok = client.post(
        f"/admin/users/{account_env['emp_id']}/password-reset",
        headers=hr_headers,
    ).json()["reset_token"]

    # Invite token cannot be redeemed for password reset
    assert client.post(
        "/auth/password/reset/complete",
        json={"token": inv_tok, "new_password": NEW_PASS},
    ).status_code == 400

    # Reset token cannot be redeemed for invitation acceptance
    assert client.post(
        "/auth/invitations/accept",
        json={"token": reset_tok, "password": NEW_PASS},
    ).status_code == 400


def test_multiple_active_jwts_invalidated_on_password_change_and_reset(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)
    tok1 = _login(client, "emp_one", EMP_PASS)
    tok2 = _login(client, "emp_one", EMP_PASS)

    # Both tokens work initially
    assert client.get("/auth/me", headers=tok1).status_code == 200
    assert client.get("/auth/me", headers=tok2).status_code == 200

    # Password change invalidates BOTH
    assert client.post(
        "/auth/password/change",
        json={"current_password": EMP_PASS, "new_password": NEW_PASS},
        headers=tok1,
    ).status_code == 200
    assert client.get("/auth/me", headers=tok1).status_code == 401
    assert client.get("/auth/me", headers=tok2).status_code == 401

    # Fresh pair invalidated by password reset
    tok3 = _login(client, "emp_one", NEW_PASS)
    tok4 = _login(client, "emp_one", NEW_PASS)
    reset_tok = client.post(
        f"/admin/users/{account_env['emp_id']}/password-reset",
        headers=hr_headers,
    ).json()["reset_token"]
    assert client.post(
        "/auth/password/reset/complete",
        json={"token": reset_tok, "new_password": "Final!Password2029"},
    ).status_code == 200
    assert client.get("/auth/me", headers=tok3).status_code == 401
    assert client.get("/auth/me", headers=tok4).status_code == 401


def test_manager_assignment_rejected_for_non_manager_account(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)
    resp = client.post(
        f"/admin/users/{account_env['emp_id']}/assignments",
        json={"employee_id": 4},
        headers=hr_headers,
    )
    assert resp.status_code == 400


def test_weak_passwords_rejected_on_invite_change_and_reset(client, account_env):
    hr_headers = _login(client, "hr_boss", HR_PASS)
    emp_headers = _login(client, "emp_one", EMP_PASS)

    inv_tok = client.post(
        "/admin/users/invite",
        json={"username": "weak_inv", "role": "employee", "employee_id": 4},
        headers=hr_headers,
    ).json()["invite_token"]
    reset_tok = client.post(
        f"/admin/users/{account_env['emp_id']}/password-reset",
        headers=hr_headers,
    ).json()["reset_token"]

    assert client.post(
        "/auth/invitations/accept",
        json={"token": inv_tok, "password": "weak"},
    ).status_code == 400
    assert client.post(
        "/auth/password/change",
        json={"current_password": EMP_PASS, "new_password": "weak"},
        headers=emp_headers,
    ).status_code == 400
    assert client.post(
        "/auth/password/reset/complete",
        json={"token": reset_tok, "new_password": "weak"},
    ).status_code == 400
