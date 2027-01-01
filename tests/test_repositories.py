import pytest
from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine, db_session, models, session as db_session_mod
from app.repositories import (
    audit_repo,
    course_repo,
    employee_repo,
    skill_repo,
    survey_repo,
)
from app.security.auth import AuthenticationError, AuthorizationError, Principal


@pytest.fixture
def repo_db(tmp_path):
    engine = create_db_engine(database_url=f"sqlite:///{tmp_path / 'repo_test.db'}", app_env="test")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    with db_session(factory) as s:
        sales = models.Department(name="Sales")
        rnd = models.Department(name="R&D")
        role = models.Role(role_id="ROLE_0001", onet_soc_code="41-9031.00", role_title="Sales Engineers")
        py_skill = models.Skill(name="Python", onet_family="software")
        sql_skill = models.Skill(name="SQL", onet_family="software")
        course_py = models.Course(course_title="Python 101", target_skill="Python", difficulty="Beginner", duration_days=5)
        course_sql = models.Course(course_title="SQL Mastery", target_skill="SQL", difficulty="Intermediate", duration_days=7)
        s.add_all([sales, rnd, role, py_skill, sql_skill, course_py, course_sql])
        s.flush()

        s.add(models.RoleSkill(onet_soc_code="41-9031.00", skill_id=py_skill.id, relevance_score=4.5, skill_type="Software"))

        e1 = models.Employee(employee_id=1, department_id=sales.id, job_role="Sales Executive", onet_soc_code="41-9031.00", age=30, monthly_income=5000)
        e2 = models.Employee(employee_id=2, department_id=sales.id, job_role="Manager", onet_soc_code="41-9031.00", age=40, monthly_income=9000)
        e3 = models.Employee(employee_id=3, department_id=rnd.id, job_role="Research Scientist", onet_soc_code=None, age=35, monthly_income=7000)
        s.add_all([e1, e2, e3])
        s.flush()

        s.add_all([
            models.EmployeeAttritionScore(employee_id=1, attrition_probability=0.80, risk_bucket="High", model_version="1.0.0"),
            models.EmployeeAttritionScore(employee_id=2, attrition_probability=0.25, risk_bucket="Low", model_version="1.0.0"),
            models.EmployeeAttritionScore(employee_id=3, attrition_probability=0.50, risk_bucket="Medium", model_version="1.0.0"),
            models.EmployeeSkill(employee_id=1, skill_id=py_skill.id, source="synthetic"),
            models.EmployeeSkill(employee_id=3, skill_id=sql_skill.id, source="synthetic"),
            models.EmployeeSkillGap(employee_id=1, skill_id=sql_skill.id, onet_soc_code="41-9031.00", importance_score=4.0),
            models.EmployeeSkillGap(employee_id=3, skill_id=py_skill.id, onet_soc_code=None, importance_score=3.5),
            models.CourseRecommendation(employee_id=1, course_id=course_sql.id, target_skill="SQL", cosine_score=0.8, importance_score=4.0, weighted_score=0.78, rank=1, engine_version="v3"),
            models.CourseRecommendation(employee_id=3, course_id=course_py.id, target_skill="Python", cosine_score=0.75, importance_score=3.5, weighted_score=0.73, rank=1, engine_version="v3"),
            models.SurveyEngagementRecord(survey_employee_id=999, survey_date="2026-01-01", engagement_score=4.0, satisfaction_score=3.0, work_life_balance_score=5.0),
        ])
        s.flush()
        s.add(models.SurveyPerformanceRecord(survey_employee_id=999, performance_score="Exceeds", current_employee_rating=4.0))
        s.commit()

    yield factory
    engine.dispose()


HR = Principal(username="hr", role="hr_admin")
MGR = Principal(username="mgr", role="manager", employee_id=2, managed_employee_ids=frozenset({1}))
EMP = Principal(username="emp", role="employee", employee_id=1)


def test_hr_admin_can_retrieve_all_employees_and_attrition(repo_db):
    with db_session(repo_db) as db:
        emps = employee_repo.list_employees(db, HR)
        assert [e.employee_id for e in emps] == [1, 2, 3]
        assert employee_repo.get_employee_by_id(db, 3, HR) is not None
        score = employee_repo.get_employee_attrition_score(db, 1, HR)
        assert score is not None and score.risk_bucket == "High"
        summary = employee_repo.get_attrition_summary(db, HR)
        assert summary["total_employees"] == 3


def test_manager_scoped_to_self_and_managed_only(repo_db):
    with db_session(repo_db) as db:
        emps = employee_repo.list_employees(db, MGR)
        assert [e.employee_id for e in emps] == [1, 2]
        assert employee_repo.get_employee_by_id(db, 1, MGR) is not None
        assert employee_repo.get_employee_by_id(db, 2, MGR) is not None
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_by_id(db, 3, MGR)


def test_employee_scoped_to_self_only(repo_db):
    with db_session(repo_db) as db:
        emps = employee_repo.list_employees(db, EMP)
        assert [e.employee_id for e in emps] == [1]
        assert employee_repo.get_employee_by_id(db, 1, EMP) is not None
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_by_id(db, 2, EMP)
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_by_id(db, 3, EMP)


def test_unauthenticated_principal_rejected(repo_db):
    with db_session(repo_db) as db:
        with pytest.raises(AuthenticationError):
            employee_repo.list_employees(db, None)
        with pytest.raises(AuthenticationError):
            survey_repo.get_engagement_summary(db, None)


def test_skills_and_gaps_enforce_employee_scope(repo_db):
    with db_session(repo_db) as db:
        assert len(skill_repo.get_employee_skills(db, 1, EMP)) == 1
        assert len(skill_repo.get_employee_skill_gaps(db, 1, MGR)) == 1
        with pytest.raises(AuthorizationError):
            skill_repo.get_employee_skills(db, 3, EMP)
        with pytest.raises(AuthorizationError):
            skill_repo.get_employee_skill_gaps(db, 3, MGR)
        with pytest.raises(AuthorizationError):
            skill_repo.get_org_top_missing_skills(db, EMP)
        assert len(skill_repo.get_org_top_missing_skills(db, HR)) == 2


def test_course_recommendations_enforce_employee_scope(repo_db):
    with db_session(repo_db) as db:
        assert len(course_repo.get_employee_recommendations(db, 1, EMP)) == 1
        assert len(course_repo.get_employee_recommendations(db, 1, MGR)) == 1
        with pytest.raises(AuthorizationError):
            course_repo.get_employee_recommendations(db, 3, MGR)
        with pytest.raises(AuthorizationError):
            course_repo.get_employee_recommendations(db, 3, EMP)


def test_manager_and_employee_blocked_from_attrition_predictions(repo_db):
    with db_session(repo_db) as db:
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_attrition_score(db, 1, MGR)
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_attrition_score(db, 1, EMP)
        with pytest.raises(AuthorizationError):
            employee_repo.get_attrition_summary(db, MGR)
        with pytest.raises(AuthorizationError):
            audit_repo.record_prediction(db, MGR, "1.0.0", 0.5, "Medium", employee_id=1)


def test_prediction_logs_append_only_and_scoped(repo_db):
    with db_session(repo_db) as db:
        audit_repo.record_prediction(db, HR, "1.0.0", 0.8, "High", employee_id=1)
        audit_repo.record_prediction(db, HR, "1.0.0", 0.4, "Medium", employee_id=3)
        db.commit()

    with db_session(repo_db) as db:
        assert len(audit_repo.get_prediction_logs_for_employee(db, 1, EMP)) == 1
        assert len(audit_repo.get_prediction_logs_for_employee(db, 1, MGR)) == 1
        with pytest.raises(AuthorizationError):
            audit_repo.get_prediction_logs_for_employee(db, 3, MGR)
        with pytest.raises(AuthorizationError):
            audit_repo.list_all_prediction_logs(db, MGR)
        assert len(audit_repo.list_all_prediction_logs(db, HR)) == 2


def test_survey_repository_isolated_and_hr_admin_only(repo_db):
    with db_session(repo_db) as db:
        summary = survey_repo.get_engagement_summary(db, HR)
        assert summary["total_records"] == 1
        assert summary["avg_engagement_score"] == 4.0
        assert len(survey_repo.list_engagement_records(db, HR)) == 1
        assert len(survey_repo.list_performance_records(db, HR)) == 1

        for unauthorized in (MGR, EMP):
            with pytest.raises(AuthorizationError):
                survey_repo.get_engagement_summary(db, unauthorized)
            with pytest.raises(AuthorizationError):
                survey_repo.list_engagement_records(db, unauthorized)
            with pytest.raises(AuthorizationError):
                survey_repo.list_performance_records(db, unauthorized)


def test_pagination_filtering_and_invalid_sort_rejected(repo_db):
    with db_session(repo_db) as db:
        sales_only = employee_repo.list_employees(db, HR, department_name="Sales", sort_by="employee_id", sort_dir="desc")
        assert [e.employee_id for e in sales_only] == [2, 1]

        paged = course_repo.list_courses(db, EMP, difficulty="Beginner", limit=1, offset=0)
        assert len(paged) == 1 and paged[0].course_title == "Python 101"

        with pytest.raises(ValueError, match="limit"):
            employee_repo.list_employees(db, HR, limit=0)
        with pytest.raises(ValueError, match="limit"):
            employee_repo.list_employees(db, HR, limit=9999)
        with pytest.raises(ValueError, match="Unsupported sort field"):
            employee_repo.list_employees(db, HR, sort_by="password_hash; DROP TABLE employees")
        with pytest.raises(ValueError, match="sort_dir"):
            course_repo.list_courses(db, EMP, sort_dir="sideways")


def test_repositories_never_initialize_global_engine(repo_db):
    db_session_mod.reset_engine()
    with db_session(repo_db) as db:
        employee_repo.list_employees(db, HR)
        skill_repo.list_skills(db, HR)
        course_repo.list_courses(db, HR)
        survey_repo.get_engagement_summary(db, HR)
        audit_repo.list_all_prediction_logs(db, HR)
    assert db_session_mod._engine is None


# --- Final security audit edge-case tests ---


def test_malformed_principal_and_invalid_role_rejected(repo_db):
    fake_role = Principal(username="bad", role="superadmin")
    with db_session(repo_db) as db:
        for bad_principal in (None, "not-a-principal", {"role": "hr_admin"}, fake_role):
            with pytest.raises(AuthenticationError):
                employee_repo.list_employees(db, bad_principal)
            with pytest.raises(AuthenticationError):
                skill_repo.list_roles(db, bad_principal)
            with pytest.raises(AuthenticationError):
                survey_repo.get_engagement_summary(db, bad_principal)


def test_employee_with_missing_employee_id_sees_nothing(repo_db):
    unlinked_emp = Principal(username="ghost_emp", role="employee", employee_id=None)
    with db_session(repo_db) as db:
        assert employee_repo.list_employees(db, unlinked_emp) == []
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_by_id(db, 1, unlinked_emp)
        with pytest.raises(AuthorizationError):
            skill_repo.get_employee_skills(db, 1, unlinked_emp)
        with pytest.raises(AuthorizationError):
            course_repo.get_employee_recommendations(db, 1, unlinked_emp)
        with pytest.raises(AuthorizationError):
            audit_repo.get_prediction_logs_for_employee(db, 1, unlinked_emp)


def test_manager_with_empty_managed_list_and_no_id_fails_closed(repo_db):
    empty_mgr = Principal(username="empty_mgr", role="manager", employee_id=None, managed_employee_ids=frozenset())
    with db_session(repo_db) as db:
        assert employee_repo.list_employees(db, empty_mgr) == []
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_by_id(db, 1, empty_mgr)
        with pytest.raises(AuthorizationError):
            employee_repo.get_employee_by_id(db, 2, empty_mgr)


def test_employee_blocked_from_other_employee_prediction_history(repo_db):
    with db_session(repo_db) as db:
        audit_repo.record_prediction(db, HR, "1.0.0", 0.5, "Medium", employee_id=2)
        db.commit()

    with db_session(repo_db) as db:
        with pytest.raises(AuthorizationError):
            audit_repo.get_prediction_logs_for_employee(db, 2, EMP)
        with pytest.raises(AuthorizationError):
            skill_repo.get_employee_skill_gaps(db, 2, EMP)
        with pytest.raises(AuthorizationError):
            course_repo.get_employee_recommendations(db, 2, EMP)


def test_skill_prefix_like_wildcards_escaped(repo_db):
    with db_session(repo_db) as db:
        # '%' must be treated literally, not match all skills
        assert skill_repo.list_skills(db, HR, name_prefix="%") == []
        assert skill_repo.list_skills(db, HR, name_prefix="_") == []
        assert [s.name for s in skill_repo.list_skills(db, HR, name_prefix="py")] == ["Python"]


def test_boolean_pagination_and_negative_offset_rejected(repo_db):
    with db_session(repo_db) as db:
        with pytest.raises(ValueError, match="limit"):
            employee_repo.list_employees(db, HR, limit=True)
        with pytest.raises(ValueError, match="offset"):
            employee_repo.list_employees(db, HR, offset=-1)
        with pytest.raises(ValueError, match="offset"):
            employee_repo.list_employees(db, HR, offset=False)


def test_manager_can_read_org_skill_aggregates_but_not_attrition_or_survey(repo_db):
    with db_session(repo_db) as db:
        # Matches Phase 2 DASHBOARD_READ (aggregate counts only, no employee PII)
        org_gaps = skill_repo.get_org_top_missing_skills(db, MGR)
        assert len(org_gaps) == 2
        assert all(set(row.keys()) == {"skill", "missing_count", "avg_importance_score"} for row in org_gaps)

        # Must remain denied
        with pytest.raises(AuthorizationError):
            employee_repo.get_attrition_summary(db, MGR)
        with pytest.raises(AuthorizationError):
            survey_repo.get_engagement_summary(db, MGR)
