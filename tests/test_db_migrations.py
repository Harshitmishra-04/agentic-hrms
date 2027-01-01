from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import inspect

from app.db import create_db_engine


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


def _make_alembic_config(db_url: str) -> Config:
    ini_path = Path(__file__).resolve().parent.parent / "alembic.ini"
    cfg = Config(str(ini_path))
    cfg.attributes["database_url"] = db_url
    return cfg


def test_alembic_upgrade_head_and_downgrade_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file}"
    cfg = _make_alembic_config(db_url)

    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == "0002_user_accounts"

    command.upgrade(cfg, "head")

    engine = create_db_engine(database_url=db_url, app_env="test")
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert EXPECTED_TABLES.issubset(tables)

        # Verify survey tables remain isolated after migration
        for survey_table in ("survey_engagement_records", "survey_performance_records"):
            fks = inspector.get_foreign_keys(survey_table)
            assert all(fk["referred_table"] != "employees" for fk in fks)
    finally:
        engine.dispose()

    # Verify clean downgrade and re-upgrade
    command.downgrade(cfg, "base")
    engine = create_db_engine(database_url=db_url, app_env="test")
    try:
        remaining = set(inspect(engine).get_table_names()) - {"alembic_version"}
        assert remaining == set()
    finally:
        engine.dispose()

    command.upgrade(cfg, "head")
    engine = create_db_engine(database_url=db_url, app_env="test")
    try:
        assert EXPECTED_TABLES.issubset(set(inspect(engine).get_table_names()))
    finally:
        engine.dispose()
