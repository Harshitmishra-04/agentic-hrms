import json
import time

import pytest

from app.security import auth, rbac, session


TEST_SECRET = "test-only-signing-secret-with-more-than-32-chars!"


@pytest.fixture
def configured_auth_env(monkeypatch, test_db_factory):
    from app.db import db_session, models

    hr_hash = auth.hash_password("hr-pass-123", scheme="pbkdf2_sha256")
    mgr_hash = auth.hash_password("mgr-pass-123", scheme="pbkdf2_sha256")
    emp_hash = auth.hash_password("emp-pass-123", scheme="pbkdf2_sha256")

    with db_session(test_db_factory) as s:
        alice = models.User(
            username="alice_hr",
            password_hash=hr_hash,
            role="hr_admin",
            is_active=True,
            token_version=0,
        )
        bob = models.User(
            username="bob_mgr",
            password_hash=mgr_hash,
            role="manager",
            employee_id=2,
            department="Research & Development",
            is_active=True,
            token_version=0,
        )
        carol = models.User(
            username="carol_emp",
            password_hash=emp_hash,
            role="employee",
            employee_id=1,
            department="Sales",
            is_active=True,
            token_version=0,
        )
        s.add_all([alice, bob, carol])
        s.flush()
        s.add_all([
            models.ManagerEmployeeAssignment(manager_user_id=bob.id, employee_id=1),
            models.ManagerEmployeeAssignment(manager_user_id=bob.id, employee_id=4),
        ])
        s.commit()

    users = {
        "alice_hr": {
            "password_hash": hr_hash,
            "role": "hr_admin",
        },
        "bob_mgr": {
            "password_hash": mgr_hash,
            "role": "manager",
            "employee_id": 2,
            "department": "Research & Development",
            "managed_employee_ids": [1, 4],
        },
        "carol_emp": {
            "password_hash": emp_hash,
            "role": "employee",
            "employee_id": 1,
            "department": "Sales",
        },
    }
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("AUTH_TOKEN_TTL_SECONDS", "3600")
    monkeypatch.setenv("AUTH_USERS_JSON", json.dumps(users))
    auth.default_login_rate_limiter.reset()
    yield users
    auth.default_login_rate_limiter.reset()


def _login_header(client, username: str, password: str) -> dict:
    resp = client.post("/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# --- Authentication tests ---


def test_valid_login_and_me_endpoint(client, configured_auth_env):
    resp = client.post("/auth/login", json={"username": "alice_hr", "password": "hr-pass-123"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["username"] == "alice_hr"
    assert body["user"]["role"] == "hr_admin"

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200
    assert me.json()["username"] == "alice_hr"
    assert me.json()["role"] == "hr_admin"


def test_invalid_password_returns_generic_401(client, configured_auth_env):
    resp = client.post("/auth/login", json={"username": "alice_hr", "password": "wrong"})
    assert resp.status_code == 401
    assert resp.json()["detail"] == auth.GENERIC_AUTH_ERROR


def test_unknown_username_returns_generic_401(client, configured_auth_env):
    resp = client.post("/auth/login", json={"username": "nobody", "password": "wrong"})
    assert resp.status_code == 401
    assert resp.json()["detail"] == auth.GENERIC_AUTH_ERROR


def test_missing_credentials_returns_400(client, configured_auth_env):
    resp = client.post("/auth/login", json={})
    assert resp.status_code == 400


def test_expired_token_rejected(configured_auth_env):
    principal = auth.Principal(username="alice_hr", role="hr_admin")
    expired_token = auth.create_access_token(principal, expires_in=-10)
    with pytest.raises(auth.AuthenticationError, match="expired"):
        auth.verify_access_token(expired_token)


def test_tampered_token_rejected(configured_auth_env):
    principal = auth.Principal(username="carol_emp", role="employee", employee_id=1)
    token = auth.create_access_token(principal)
    header, payload, sig = token.split(".")
    # Tamper payload by changing role string indirectly
    tampered_sig = ("A" if sig[0] != "A" else "B") + sig[1:]
    with pytest.raises(auth.AuthenticationError):
        auth.verify_access_token(f"{header}.{payload}.{tampered_sig}")


def test_missing_or_weak_signing_secret_rejected_in_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    with pytest.raises(auth.AuthConfigError):
        auth.get_signing_secret()

    monkeypatch.setenv("AUTH_SECRET_KEY", "too-short")
    with pytest.raises(auth.AuthConfigError):
        auth.get_signing_secret()


def test_wildcard_cors_rejected(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*")
    with pytest.raises(auth.AuthConfigError):
        auth.get_cors_allowed_origins()


# --- Authorization tests ---


def test_unauthenticated_access_returns_401(client, configured_auth_env):
    assert client.get("/dashboard/summary").status_code == 401
    assert client.get("/employees/1").status_code == 401
    assert client.post("/agent/workforce-check", json={"employee_id": 1}).status_code == 401
    assert client.post("/rag/ask", json={"query": "leave policy"}).status_code == 401


def test_employee_scoped_access_and_forged_role_ignored(client, configured_auth_env):
    headers = _login_header(client, "carol_emp", "emp-pass-123")

    # Employee cannot access org-wide dashboard
    assert client.get("/dashboard/summary", headers=headers).status_code == 403

    # Employee can access own record (1) but NOT another employee (2)
    assert client.get("/employees/1", headers=headers).status_code == 200
    assert client.get("/employees/2", headers=headers).status_code == 403

    # Forged user_role='hr_admin' cannot escalate privileges!
    resp = client.post(
        "/agent/workforce-check",
        json={"employee_id": 1, "user_role": "hr_admin"},
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_role"] == "employee"
    assert body["summary"]["blocked_steps"] == 2

    # Forged employee_id outside scope returns 403 even with forged role
    resp_other = client.post(
        "/agent/workforce-check",
        json={"employee_id": 2, "user_role": "hr_admin"},
        headers=headers,
    )
    assert resp_other.status_code == 403


def test_manager_scope_enforced(client, configured_auth_env, sample_employee_payload):
    headers = _login_header(client, "bob_mgr", "mgr-pass-123")

    # Manager can view dashboard and managed/self employees (1, 2, 4)
    assert client.get("/dashboard/summary", headers=headers).status_code == 200
    assert client.get("/employees/1", headers=headers).status_code == 200
    assert client.get("/employees/2", headers=headers).status_code == 200
    assert client.get("/employees/4", headers=headers).status_code == 200

    # Manager cannot view employees outside managed scope (e.g. 5)
    assert client.get("/employees/5", headers=headers).status_code == 403

    # Manager cannot invoke attrition prediction (hr_admin only)
    assert client.post("/predict/attrition", json=sample_employee_payload, headers=headers).status_code == 403


def test_hr_admin_has_full_access(client, configured_auth_env, sample_employee_payload):
    headers = _login_header(client, "alice_hr", "hr-pass-123")

    assert client.get("/dashboard/summary", headers=headers).status_code == 200
    assert client.get("/employees/1", headers=headers).status_code == 200
    assert client.get("/employees/5", headers=headers).status_code == 200
    assert client.post("/predict/attrition", json=sample_employee_payload, headers=headers).status_code == 200

    wf = client.post("/agent/workforce-check", json={"employee_id": 1}, headers=headers)
    assert wf.status_code == 200
    assert wf.json()["user_role"] == "hr_admin"
    assert wf.json()["summary"]["successful_steps"] == 5


# --- Streamlit session helper tests ---


def test_streamlit_session_login_expiry_and_logout(configured_auth_env, test_db_factory):
    from app.db import db_session

    state = {}

    with db_session(test_db_factory) as db:
        # Unauthenticated user has no principal
        assert session.get_authenticated_principal(state, db=db) is None

        # Login stores verified token and derives role from database user
        principal = session.login_session(state, "carol_emp", "emp-pass-123", db=db)
        assert principal.role == "employee"
        assert session.SESSION_TOKEN_KEY in state

        resolved = session.get_authenticated_principal(state, db=db)
        assert resolved is not None
        assert resolved.username == "carol_emp"
        assert resolved.role == "employee"
        assert resolved.employee_id == 1

        # Logout clears session state
        session.logout_session(state)
        assert session.get_authenticated_principal(state, db=db) is None
        assert session.SESSION_TOKEN_KEY not in state

        # Expired session token is cleared and requires reauthentication
        expired = auth.create_access_token(principal, expires_in=-5)
        state[session.SESSION_TOKEN_KEY] = expired
        assert session.get_authenticated_principal(state, db=db) is None
        assert session.SESSION_TOKEN_KEY not in state


def test_direct_rbac_guards_enforce_permissions():
    emp = auth.Principal(username="carol_emp", role="employee", employee_id=1)
    with pytest.raises(auth.AuthorizationError):
        rbac.require_permission(emp, rbac.Permission.DASHBOARD_READ)
    with pytest.raises(auth.AuthorizationError):
        rbac.require_employee_access(emp, 2)
    rbac.require_employee_access(emp, 1)


def test_login_rate_limiter_blocks_repeated_failures(configured_auth_env):
    limiter = auth.LoginRateLimiter(max_attempts=3, window_seconds=300, lockout_seconds=300)
    for _ in range(3):
        with pytest.raises(auth.AuthenticationError):
            auth.authenticate_user("alice_hr", "bad-pass", rate_limiter=limiter, allow_legacy=True)
    with pytest.raises(auth.RateLimitError):
        auth.authenticate_user("alice_hr", "hr-pass-123", rate_limiter=limiter, allow_legacy=True)


# --- Security review regression tests ---


def _sign_raw(header_json: str, payload_json: str, secret: str) -> str:
    import hashlib
    import hmac

    h = auth._b64url_encode(header_json.encode("utf-8"))
    p = auth._b64url_encode(payload_json.encode("utf-8"))
    sig = auth._b64url_encode(
        hmac.new(secret.encode("utf-8"), f"{h}.{p}".encode("ascii"), hashlib.sha256).digest()
    )
    return f"{h}.{p}.{sig}"


def test_unsigned_and_unsupported_alg_tokens_rejected(configured_auth_env):
    now = int(time.time())
    payload = json.dumps(
        {"sub": "alice_hr", "role": "hr_admin", "iat": now, "exp": now + 60, "jti": "abc"}
    )
    none_token = _sign_raw(json.dumps({"alg": "none", "typ": "JWT"}), payload, TEST_SECRET)
    hs512_token = _sign_raw(json.dumps({"alg": "HS512", "typ": "JWT"}), payload, TEST_SECRET)
    bad_typ_token = _sign_raw(json.dumps({"alg": "HS256", "typ": "OTHER"}), payload, TEST_SECRET)

    for tok in (none_token, hs512_token, bad_typ_token):
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token(tok)


def test_malformed_and_duplicate_claim_tokens_rejected(configured_auth_env):
    now = int(time.time())
    hdr = json.dumps({"alg": "HS256", "typ": "JWT"})

    cases = [
        # Missing jti
        json.dumps({"sub": "alice_hr", "role": "hr_admin", "iat": now, "exp": now + 60}),
        # Future iat
        json.dumps({"sub": "alice_hr", "role": "hr_admin", "iat": now + 600, "exp": now + 900, "jti": "j1"}),
        # Malformed employee_id (string)
        json.dumps({"sub": "carol_emp", "role": "employee", "employee_id": "1", "iat": now, "exp": now + 60, "jti": "j2"}),
        # Malformed managed_employee_ids (contains bool)
        json.dumps({"sub": "bob_mgr", "role": "manager", "managed_employee_ids": [True], "iat": now, "exp": now + 60, "jti": "j3"}),
        # Duplicate JSON key (role confusion attempt)
        f'{{"sub":"carol_emp","role":"employee","role":"hr_admin","iat":{now},"exp":{now+60},"jti":"j4"}}',
    ]
    for payload in cases:
        tok = _sign_raw(hdr, payload, TEST_SECRET)
        with pytest.raises(auth.AuthenticationError):
            auth.verify_access_token(tok)


def test_invalid_auth_users_json_and_duplicate_usernames_rejected(monkeypatch):
    monkeypatch.setenv("AUTH_USERS_JSON", "{not-valid-json")
    with pytest.raises(auth.AuthConfigError):
        auth._load_configured_users()

    dup = '{"u":{"password_hash":"x","role":"employee"},"u":{"password_hash":"y","role":"hr_admin"}}'
    monkeypatch.setenv("AUTH_USERS_JSON", dup)
    with pytest.raises(auth.AuthConfigError):
        auth._load_configured_users()


def test_weak_pbkdf2_iterations_and_malformed_hashes_rejected():
    weak_hash = "pbkdf2_sha256$1000$AAAAAAAAAAAAAAAAAAAAAA$BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"
    assert auth.verify_password("anything", weak_hash) is False
    assert auth.verify_password("anything", "not-a-valid-hash") is False
    assert auth.verify_password("anything", "$2b$12$malformed") is False


def test_staging_env_still_rejects_short_secret(monkeypatch):
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("AUTH_SECRET_KEY", "short-secret")
    with pytest.raises(auth.AuthConfigError):
        auth.get_signing_secret()


def test_agentic_workflow_fails_closed_and_enforces_principal():
    from app.services import agentic_service

    # Without principal, default role is least-privileged 'employee' (cannot calculate_skill_gap)
    unauth_res = agentic_service.run_agentic_workflow(employee_id=1, query="Calculate skill gap")
    assert "not authorized" in unauth_res["messages"][-2].content.lower()

    # With employee principal, accessing another employee raises AuthorizationError even with forged role
    emp = auth.Principal(username="carol_emp", role="employee", employee_id=1)
    with pytest.raises(auth.AuthorizationError):
        agentic_service.run_agentic_workflow(
            employee_id=2,
            query="Show employee profile",
            user_role="hr_admin",
            principal=emp,
        )


def test_frontend_helpers_require_principal_and_guard_org_gap_analytics():
    src = open("frontend/app.py", encoding="utf-8").read()
    assert "def build_org_gap_analytics(principal: Principal)" in src
    assert "require_permission(principal, Permission.DASHBOARD_READ)" in src
    assert "def compute_target_role_readiness(employee_id: int, target_onet: str, principal: Principal)" in src
    assert "require_employee_access(principal, int(employee_id))" in src
    assert "if _can_view_dashboard:\n                org_gap_df = build_org_gap_analytics(current_principal)" in src
