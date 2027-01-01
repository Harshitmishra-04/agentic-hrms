import pytest

from app.db import DatabaseConfigError, db_session, get_database_config, models
from app.security import auth
from app.security.auth import AuthorizationError, Principal
from app.services import (
    agentic_service,
    attrition_service,
    engagement_service,
    recommendation_service,
    skill_gap_service,
)

HR = Principal(username="hr_user", role="hr_admin")
MGR = Principal(username="mgr_user", role="manager", employee_id=2, managed_employee_ids=frozenset({1}))
EMP = Principal(username="emp_user", role="employee", employee_id=1)


def test_predict_single_employee_db_logs_via_audit_repo(test_db_factory, sample_employee_payload):
    with db_session(test_db_factory) as db:
        result = attrition_service.predict_single_employee_db(db, HR, sample_employee_payload)
        assert 0.0 <= result["attrition_probability"] <= 1.0
        assert result["risk_bucket"] in {"Low", "Medium", "High"}

    with db_session(test_db_factory) as db:
        logs = db.query(models.PredictionLog).all()
        assert len(logs) == 1
        assert logs[0].requested_by_user == "hr_user"
        assert logs[0].risk_level == result["risk_bucket"]


def test_employee_intelligence_db_preserves_shape_and_rbac(test_db_factory):
    with db_session(test_db_factory) as db:
        hr_rec = attrition_service.get_employee_intelligence_db(db, 1, HR)
        assert hr_rec["employee_id"] == 1
        assert hr_rec["attrition_probability"] == 0.85
        assert hr_rec["avg_engagement_score"] is None
        assert hr_rec["top_course_recommendation"] == "SQL Mastery"

        emp_rec = attrition_service.get_employee_intelligence_db(db, 1, EMP)
        assert emp_rec["employee_id"] == 1
        assert emp_rec["attrition_probability"] is None  # restricted from employee
        assert emp_rec["risk_bucket"] is None

        with pytest.raises(AuthorizationError):
            attrition_service.get_employee_intelligence_db(db, 2, EMP)


def test_skill_gap_and_recommendation_services_db(test_db_factory):
    with db_session(test_db_factory) as db:
        org_sum = skill_gap_service.get_org_skill_gaps_summary_db(db, HR)
        assert org_sum["total_unique_missing_skills"] == 1
        assert skill_gap_service.get_org_avg_skill_gap_count_db(db, HR) == 1.0
        top = skill_gap_service.get_top_missing_skills_db(db, HR, limit=5)
        assert top[0]["skill"] == "SQL" and top[0]["missing_count"] == 4

        emp_gaps = skill_gap_service.get_employee_skill_gaps_db(db, 1, EMP)
        assert emp_gaps == [{"skill": "SQL", "importance_score": 4.0}]

        catalog = recommendation_service.get_course_catalog_db(db, EMP)
        assert len(catalog) == 2
        emp_recs = recommendation_service.get_employee_recommendations_db(db, 1, EMP)
        assert emp_recs == {"recommended_course_1": "SQL Mastery"}
        rec_sum = recommendation_service.get_recommendations_summary_db(db, HR)
        assert rec_sum["total_recommendations"] == 4


def test_workforce_check_db_enforces_roles_and_scope(test_db_factory):
    with db_session(test_db_factory) as db:
        hr_out = agentic_service.run_workforce_check_db(1, HR, db)
        assert hr_out["summary"]["successful_steps"] == 5
        assert hr_out["summary"]["blocked_steps"] == 0

        emp_out = agentic_service.run_workforce_check_db(1, EMP, db)
        assert emp_out["user_role"] == "employee"
        assert emp_out["summary"]["blocked_steps"] == 2

        with pytest.raises(AuthorizationError):
            agentic_service.run_workforce_check_db(2, EMP, db)


def test_manager_dashboard_summary_hides_attrition_and_survey(client, test_db_factory, monkeypatch):
    with db_session(test_db_factory) as s:
        mgr = models.User(
            username="mgr_dash",
            password_hash=auth.hash_password("mgr-pass-123", scheme="pbkdf2_sha256"),
            role="manager",
            employee_id=2,
            is_active=True,
            token_version=0,
        )
        s.add(mgr)
        s.flush()
        s.add(models.ManagerEmployeeAssignment(manager_user_id=mgr.id, employee_id=1))
        s.commit()

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-for-phase-3e-manager-check-32+!")
    auth.default_login_rate_limiter.reset()

    tok = client.post("/auth/login", json={"username": "mgr_dash", "password": "mgr-pass-123"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    summary = client.get("/dashboard/summary", headers=headers)
    assert summary.status_code == 200
    body = summary.json()
    assert body["attrition"] == {}
    assert body["engagement"] == {}
    assert body["skills"]["total_unique_missing_skills"] == 1

    # Department attrition breakdown remains hr_admin-only
    assert client.get("/dashboard/attrition-by-department", headers=headers).status_code == 403


def test_production_missing_db_url_fails_closed(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(DatabaseConfigError):
        get_database_config()


def test_employee_blocked_from_all_dashboard_endpoints(client, test_db_factory, monkeypatch):
    with db_session(test_db_factory) as s:
        s.add(
            models.User(
                username="emp_dash",
                password_hash=auth.hash_password("emp-pass-123", scheme="pbkdf2_sha256"),
                role="employee",
                employee_id=1,
                is_active=True,
                token_version=0,
            )
        )
        s.commit()

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-for-phase-3e-employee-check-32+!")
    auth.default_login_rate_limiter.reset()

    tok = client.post("/auth/login", json={"username": "emp_dash", "password": "emp-pass-123"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    for path in (
        "/dashboard/summary",
        "/dashboard/attrition-by-department",
        "/dashboard/skill-gaps",
        "/dashboard/recommendations",
    ):
        assert client.get(path, headers=headers).status_code == 403


def test_direct_service_aggregates_enforce_permissions(test_db_factory):
    with db_session(test_db_factory) as db:
        with pytest.raises(AuthorizationError):
            attrition_service.get_attrition_by_department_db(db, MGR)
        with pytest.raises(AuthorizationError):
            attrition_service.get_attrition_by_department_db(db, EMP)
        with pytest.raises(AuthorizationError):
            skill_gap_service.get_org_skill_gaps_summary_db(db, EMP)
        with pytest.raises(AuthorizationError):
            skill_gap_service.get_org_avg_skill_gap_count_db(db, EMP)
        with pytest.raises(AuthorizationError):
            recommendation_service.get_recommendations_summary_db(db, EMP)


def test_workforce_check_db_sanitizes_internal_step_errors(test_db_factory, monkeypatch):
    def leak_boom(*_args, **_kwargs):
        raise RuntimeError("SECRET_DB_CONN_STRING leaked detail")

    monkeypatch.setattr(attrition_service, "get_employee_intelligence_db", leak_boom)
    with db_session(test_db_factory) as db:
        result = agentic_service.run_workforce_check_db(1, HR, db)

    step1 = result["trace"][0]
    assert step1["status"] == "error"
    assert step1["error"] == "Internal step error."
    assert "SECRET_DB_CONN_STRING" not in step1["error"]


def test_api_returns_503_on_database_config_error(monkeypatch):
    from fastapi.testclient import TestClient

    from app.db.session import get_db
    from app.main import app

    def broken_db():
        raise DatabaseConfigError("DATABASE_URL is required (secret-never-shown)")

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-for-phase-3e-503-check-32+!")
    auth.default_login_rate_limiter.reset()

    tok = auth.create_access_token(auth.Principal(username="hr_503", role="hr_admin"))

    app.dependency_overrides[get_db] = broken_db
    try:
        with TestClient(app) as c:
            resp = c.get("/dashboard/summary", headers={"Authorization": f"Bearer {tok}"})
            assert resp.status_code == 503
            assert resp.json()["detail"] == "Database service is not configured."
            assert "secret-never-shown" not in resp.text
    finally:
        app.dependency_overrides.pop(get_db, None)
