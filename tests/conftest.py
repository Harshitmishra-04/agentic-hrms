import pytest


@pytest.fixture(scope="session")
def sample_employee_payload():
    import pandas as pd

    row = pd.read_csv("data/processed/employees.csv").iloc[0].to_dict()
    payload = {}
    for key, value in row.items():
        payload[key] = value.item() if hasattr(value, "item") else value
    return payload


@pytest.fixture
def test_db_factory(tmp_path):
    """Create a fresh, seeded temporary SQLite DB for repository/API tests."""
    from sqlalchemy.orm import sessionmaker

    from app.db import Base, create_db_engine, db_session, models

    engine = create_db_engine(
        database_url=f"sqlite:///{tmp_path / 'api_test.db'}",
        app_env="test",
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    with db_session(factory) as s:
        sales = models.Department(name="Sales")
        rnd = models.Department(name="Research & Development")
        role = models.Role(role_id="ROLE_0001", onet_soc_code="41-9031.00", role_title="Sales Engineers")
        py_skill = models.Skill(name="Python", onet_family="software")
        sql_skill = models.Skill(name="SQL", onet_family="software")
        course_py = models.Course(
            course_title="Python 101",
            target_skill="Python",
            difficulty="Beginner",
            duration_days=5,
        )
        course_sql = models.Course(
            course_title="SQL Mastery",
            target_skill="SQL",
            difficulty="Intermediate",
            duration_days=7,
        )
        s.add_all([sales, rnd, role, py_skill, sql_skill, course_py, course_sql])
        s.flush()

        for emp_id, dept, job_role, prob, bucket in [
            (1, sales, "Sales Executive", 0.85, "High"),
            (2, rnd, "Research Scientist", 0.25, "Low"),
            (4, rnd, "Laboratory Technician", 0.55, "Medium"),
            (5, rnd, "Research Scientist", 0.30, "Low"),
        ]:
            s.add(
                models.Employee(
                    employee_id=emp_id,
                    department_id=dept.id,
                    job_role=job_role,
                    onet_soc_code=None,
                    age=32,
                )
            )
            s.flush()
            s.add(
                models.EmployeeAttritionScore(
                    employee_id=emp_id,
                    attrition_probability=prob,
                    risk_bucket=bucket,
                    model_version="1.0.0",
                )
            )
            s.add(models.EmployeeSkill(employee_id=emp_id, skill_id=py_skill.id, source="synthetic"))
            s.add(
                models.EmployeeSkillGap(
                    employee_id=emp_id,
                    skill_id=sql_skill.id,
                    onet_soc_code="41-9031.00",
                    importance_score=4.0,
                )
            )
            s.add(
                models.CourseRecommendation(
                    employee_id=emp_id,
                    course_id=course_sql.id,
                    target_skill="SQL",
                    cosine_score=0.80,
                    importance_score=4.0,
                    weighted_score=0.78,
                    rank=1,
                    engine_version="v3",
                )
            )

        s.add(
            models.SurveyEngagementRecord(
                survey_employee_id=1001,
                survey_date="2026-01-01",
                engagement_score=3.5,
                satisfaction_score=4.0,
                work_life_balance_score=3.0,
            )
        )
        s.commit()

    yield factory
    engine.dispose()


@pytest.fixture
def client(test_db_factory):
    from fastapi.testclient import TestClient

    from app.db.session import db_session, get_db
    from app.main import app

    def _override_get_db():
        with db_session(test_db_factory) as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_db, None)
