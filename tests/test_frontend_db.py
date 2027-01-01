import pytest
from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine, db_session
from app.security.auth import AuthorizationError, Principal
from app.services import dashboard_service

HR = Principal(username="hr_ui", role="hr_admin")
MGR = Principal(username="mgr_ui", role="manager", employee_id=2, managed_employee_ids=frozenset({1}))
EMP = Principal(username="emp_ui", role="employee", employee_id=1)


def test_list_target_roles_db_returns_roles(test_db_factory):
    with db_session(test_db_factory) as db:
        roles = dashboard_service.list_target_roles_db(db, HR)
        assert roles == [{"onet_soc_code": "41-9031.00", "role_title": "Sales Engineers"}]

        emp_roles = dashboard_service.list_target_roles_db(db, EMP)
        assert len(emp_roles) == 1


def test_build_org_gap_analytics_db_and_rbac(test_db_factory):
    with db_session(test_db_factory) as db:
        rows = dashboard_service.build_org_gap_analytics_db(db, HR)
        assert isinstance(rows, list)
        # Manager allowed (DASHBOARD_READ, aggregate counts only)
        mgr_rows = dashboard_service.build_org_gap_analytics_db(db, MGR)
        assert isinstance(mgr_rows, list)
        # Employee denied
        with pytest.raises(AuthorizationError):
            dashboard_service.build_org_gap_analytics_db(db, EMP)


def test_employee_readiness_and_courses_db_and_isolation(test_db_factory):
    with db_session(test_db_factory) as db:
        data = dashboard_service.get_employee_readiness_and_courses_db(db, 1, EMP)
        assert data["course_details"] == [
            {"course_title": "SQL Mastery", "target_skill": "SQL", "difficulty": "Intermediate"}
        ]
        assert 0.0 <= data["readiness_today"] <= 100.0
        assert 0.0 <= data["projected_readiness"] <= 100.0

        with pytest.raises(AuthorizationError):
            dashboard_service.get_employee_readiness_and_courses_db(db, 2, EMP)
        with pytest.raises(AuthorizationError):
            dashboard_service.get_employee_readiness_and_courses_db(db, 4, MGR)


def test_compute_target_role_readiness_db_and_errors(test_db_factory):
    with db_session(test_db_factory) as db:
        res = dashboard_service.compute_target_role_readiness_db(db, 1, "41-9031.00", EMP)
        assert "error" in res  # fixture has no RoleSkill rows for 41-9031.00

        missing = dashboard_service.compute_target_role_readiness_db(db, 1, "99-9999.00", HR)
        assert "not found" in missing["error"].lower()

        with pytest.raises(AuthorizationError):
            dashboard_service.compute_target_role_readiness_db(db, 2, "41-9031.00", EMP)


def test_empty_database_returns_safe_empty_states(tmp_path):
    engine = create_db_engine(database_url=f"sqlite:///{tmp_path / 'empty.db'}", app_env="test")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    try:
        with db_session(factory) as db:
            assert dashboard_service.list_target_roles_db(db, HR) == []
            assert dashboard_service.build_org_gap_analytics_db(db, HR) == []
            readiness = dashboard_service.get_employee_readiness_and_courses_db(db, 1, HR)
            assert readiness["readiness_today"] == 0.0
            assert readiness["course_details"] == []
    finally:
        engine.dispose()


def test_frontend_has_no_operational_csv_reads_or_legacy_service_calls():
    import ast

    src = open("frontend/app.py", encoding="utf-8").read()
    tree = ast.parse(src)

    # Zero processed CSV path code expressions
    assert 'os.path.join("data", "processed"' not in src

    # Only the unused static O*NET reference helper may reference pd.read_csv
    read_csv_parents = []
    for func in ast.walk(tree):
        if isinstance(func, ast.FunctionDef):
            for node in ast.walk(func):
                if isinstance(node, ast.Attribute) and node.attr == "read_csv":
                    read_csv_parents.append(func.name)
    assert read_csv_parents == ["onet_basic_skill_names"]
    # Zero legacy CSV service calls
    for legacy_call in (
        "get_overall_attrition_summary()",
        "get_overall_engagement_summary()",
        "get_org_skill_gaps_summary()",
        "get_org_avg_skill_gap_count()",
        "get_attrition_by_department()",
        "get_top_missing_skills(",
        "get_recommendations_summary()",
        "get_employee_intelligence(",
        "run_workforce_check(",
    ):
        assert legacy_call not in src, f"Legacy CSV call still present: {legacy_call}"
    # No raw ORM/SQL imports in frontend
    assert "from sqlalchemy" not in src
    assert "from app.db.models" not in src


def test_get_employee_current_role_db_enforces_scope(test_db_factory):
    with db_session(test_db_factory) as db:
        role_title, onet = dashboard_service.get_employee_current_role_db(db, 1, EMP)
        assert role_title == "Sales Engineers"
        assert onet == "41-9031.00"

        with pytest.raises(AuthorizationError):
            dashboard_service.get_employee_current_role_db(db, 2, EMP)
        with pytest.raises(AuthorizationError):
            dashboard_service.get_employee_current_role_db(db, 4, MGR)


def test_session_closes_and_rolls_back_on_error(tmp_path):
    engine = create_db_engine(database_url=f"sqlite:///{tmp_path / 'rollback.db'}", app_env="test")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    captured = {}
    try:
        with pytest.raises(AuthorizationError):
            with db_session(factory) as db:
                captured["session"] = db
                dashboard_service.build_org_gap_analytics_db(db, EMP)
        # Verify the session is cleanly inactive/closed after exception
        assert not captured["session"].in_transaction()
    finally:
        engine.dispose()
