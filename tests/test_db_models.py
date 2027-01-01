import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine, db_session
from app.db import models  # noqa: F401


EXPECTED_TABLES = {
    "departments",
    "roles",
    "skills",
    "employees",
    "employee_attrition_scores",
    "role_skills",
    "employee_skills",
    "employee_skill_gaps",
    "courses",
    "course_recommendations",
    "prediction_logs",
    "survey_engagement_records",
    "survey_performance_records",
    "users",
    "manager_employee_assignments",
    "account_tokens",
}


@pytest.fixture
def temp_db_factory(tmp_path):
    engine = create_db_engine(
        database_url=f"sqlite:///{tmp_path / 'models_test.db'}",
        app_env="test",
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    yield engine, factory
    engine.dispose()


def _seed_core_employee(session, employee_id: int = 1):
    dept = models.Department(name="Sales")
    role = models.Role(role_id="ROLE_0001", onet_soc_code="41-9031.00", role_title="Sales Engineers")
    skill = models.Skill(name="Python", onet_family="software")
    course = models.Course(
        course_title="Python Foundations",
        target_skill="Python",
        difficulty="Beginner",
        duration_days=5,
    )
    emp = models.Employee(
        employee_id=employee_id,
        department=dept,
        job_role="Sales Executive",
        onet_soc_code="41-9031.00",
        age=32,
    )
    session.add_all([dept, role, skill, course, emp])
    session.flush()
    return dept, role, skill, course, emp


def test_all_13_tables_registered_and_survey_isolated(temp_db_factory):
    engine, _ = temp_db_factory
    inspector = inspect(engine)
    assert set(inspector.get_table_names()) == EXPECTED_TABLES

    # Ensure employees table has NO engagement columns
    emp_cols = {col["name"] for col in inspector.get_columns("employees")}
    assert not any("engagement" in c for c in emp_cols)

    # Ensure NEITHER survey table has a foreign key to employees
    for survey_table in ("survey_engagement_records", "survey_performance_records"):
        fks = inspector.get_foreign_keys(survey_table)
        assert all(fk["referred_table"] != "employees" for fk in fks)


def test_in_memory_sqlite_static_pool_works():
    engine = create_db_engine(database_url="sqlite:///:memory:", app_env="test")
    try:
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine)
        with db_session(factory) as session:
            session.add(models.Department(name="Engineering"))
            session.commit()
        with db_session(factory) as session:
            assert session.query(models.Department).count() == 1
    finally:
        engine.dispose()


def test_foreign_key_enforcement_and_unique_constraints(temp_db_factory):
    _, factory = temp_db_factory
    # FK violation: non-existent department_id
    with pytest.raises(IntegrityError):
        with db_session(factory) as session:
            session.add(
                models.Employee(
                    employee_id=999,
                    department_id=99999,
                    job_role="Engineer",
                    age=30,
                )
            )
            session.commit()

    # Valid seed + duplicate unique constraint violation
    with db_session(factory) as session:
        _, _, skill, _, emp = _seed_core_employee(session, employee_id=1)
        session.add(models.EmployeeSkill(employee_id=emp.employee_id, skill_id=skill.id, source="synthetic"))
        session.commit()

    with pytest.raises(IntegrityError):
        with db_session(factory) as session:
            skill_id = session.query(models.Skill).first().id
            session.add(models.EmployeeSkill(employee_id=1, skill_id=skill_id, source="synthetic"))
            session.commit()


def test_check_constraints_reject_invalid_values(temp_db_factory):
    _, factory = temp_db_factory
    with db_session(factory) as session:
        _seed_core_employee(session, employee_id=1)
        session.commit()

    # Invalid probability > 1.0
    with pytest.raises(IntegrityError):
        with db_session(factory) as session:
            session.add(
                models.EmployeeAttritionScore(
                    employee_id=1,
                    attrition_probability=1.5,
                    risk_bucket="High",
                    model_version="1.0.0",
                )
            )
            session.commit()

    # Invalid course duration <= 0
    with pytest.raises(IntegrityError):
        with db_session(factory) as session:
            session.add(
                models.Course(
                    course_title="Bad Course",
                    target_skill="SQL",
                    difficulty="Beginner",
                    duration_days=0,
                )
            )
            session.commit()

    # Invalid recommendation rank < 1
    with pytest.raises(IntegrityError):
        with db_session(factory) as session:
            course_id = session.query(models.Course).first().id
            session.add(
                models.CourseRecommendation(
                    employee_id=1,
                    course_id=course_id,
                    target_skill="Python",
                    cosine_score=0.75,
                    importance_score=0.8,
                    weighted_score=0.78,
                    rank=0,
                    engine_version="v3",
                )
            )
            session.commit()


def test_session_rollback_on_exception(temp_db_factory):
    _, factory = temp_db_factory
    with pytest.raises(RuntimeError):
        with db_session(factory) as session:
            session.add(models.Department(name="TempDept"))
            session.flush()
            raise RuntimeError("force rollback")

    with db_session(factory) as session:
        assert session.query(models.Department).filter_by(name="TempDept").count() == 0
