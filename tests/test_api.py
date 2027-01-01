import pytest

from app.db import db_session, models
from app.security import auth


@pytest.fixture
def hr_auth_headers(client, test_db_factory, monkeypatch):
    with db_session(test_db_factory) as s:
        s.add(
            models.User(
                username="test_hr",
                password_hash=auth.hash_password("test-hr-password", scheme="pbkdf2_sha256"),
                role="hr_admin",
                employee_id=None,
                is_active=True,
                token_version=0,
            )
        )
        s.commit()

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-api-signing-secret-with-at-least-32-chars!")
    monkeypatch.setenv("AUTH_TOKEN_TTL_SECONDS", "3600")
    auth.default_login_rate_limiter.reset()

    resp = client.post(
        "/auth/login",
        json={"username": "test_hr", "password": "test-hr-password"},
    )
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_predict_attrition_success(client, sample_employee_payload, hr_auth_headers):
    response = client.post("/predict/attrition", json=sample_employee_payload, headers=hr_auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["attrition_probability"] <= 1.0
    assert body["risk_bucket"] in {"Low", "Medium", "High"}


def test_predict_attrition_missing_column_returns_400(client, sample_employee_payload, hr_auth_headers):
    payload = dict(sample_employee_payload)
    payload.pop("MonthlyIncome")
    response = client.post("/predict/attrition", json=payload, headers=hr_auth_headers)
    assert response.status_code == 400


def test_predict_attrition_invalid_engagement_returns_400(client, sample_employee_payload, hr_auth_headers):
    payload = dict(sample_employee_payload)
    payload["Engagement Score"] = 9
    response = client.post("/predict/attrition", json=payload, headers=hr_auth_headers)
    assert response.status_code == 400


def test_dashboard_endpoints_return_200(client, hr_auth_headers):
    assert client.get("/dashboard/summary", headers=hr_auth_headers).status_code == 200
    assert client.get("/dashboard/attrition-by-department", headers=hr_auth_headers).status_code == 200
    assert client.get("/dashboard/skill-gaps", headers=hr_auth_headers).status_code == 200
    assert client.get("/dashboard/recommendations", headers=hr_auth_headers).status_code == 200


def test_skill_gaps_invalid_limit_returns_400(client, hr_auth_headers):
    assert client.get("/dashboard/skill-gaps?limit=0", headers=hr_auth_headers).status_code == 400


def test_employee_lookup_status_codes(client, hr_auth_headers):
    assert client.get("/employees/1", headers=hr_auth_headers).status_code == 200
    assert client.get("/employees/0", headers=hr_auth_headers).status_code == 400
    assert client.get("/employees/999999", headers=hr_auth_headers).status_code == 404


def test_workforce_check_exception_returns_500_without_name_error(client, monkeypatch, hr_auth_headers):
    from app.api import endpoints

    def boom(_employee_id, principal=None, db=None):
        raise RuntimeError("simulated workflow failure")

    monkeypatch.setattr(endpoints.agentic_service, "run_workforce_check_db", boom)
    response = client.post(
        "/agent/workforce-check",
        json={"employee_id": 1, "user_role": "hr_admin"},
        headers=hr_auth_headers,
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error."
