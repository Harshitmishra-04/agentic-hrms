import csv
from pathlib import Path

import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine, db_session, models
from app.db.importer import ImportValidationError, import_all_csvs


def _write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _create_clean_fixture_dir(base: Path):
    """Create a fully valid fixture set with zero rejections."""
    _write_csv(
        base / "role_reference.csv",
        ["role_id", "onet_soc_code", "role_title", "role_description"],
        [
            {"role_id": "ROLE_0001", "onet_soc_code": "41-9031.00", "role_title": "Sales Engineers", "role_description": "Tech sales"},
        ],
    )
    _write_csv(
        base / "role_skills.csv",
        ["O*NET-SOC Code", "Title", "Description", "Skill Name", "Relevance Score", "Skill Type"],
        [
            {"O*NET-SOC Code": "41-9031.00", "Title": "Sales Engineers", "Description": "d", "Skill Name": "Python", "Relevance Score": "4.0", "Skill Type": "Software"},
        ],
    )
    _write_csv(
        base / "courses.csv",
        ["course_title", "target_skill", "difficulty", "duration_days"],
        [
            {"course_title": "Python 101", "target_skill": "Python", "difficulty": "Beginner", "duration_days": "5"},
        ],
    )
    _write_csv(
        base / "employees.csv",
        ["EmployeeNumber", "Department", "JobRole", "Age", "MonthlyIncome", "OverTime", "Gender"],
        [
            {"EmployeeNumber": "1", "Department": "Sales", "JobRole": "Sales Executive", "Age": "35", "MonthlyIncome": "5000", "OverTime": "Yes", "Gender": ""},
        ],
    )
    _write_csv(
        base / "employee_intelligence.csv",
        ["employee_id", "attrition_probability", "risk_bucket", "avg_engagement_score"],
        [
            {"employee_id": "1", "attrition_probability": "0.85", "risk_bucket": "High", "avg_engagement_score": "4.5"},
        ],
    )
    _write_csv(
        base / "employee_skills.csv",
        ["employee_id", "current_skill", "source"],
        [
            {"employee_id": "1", "current_skill": "Python", "source": "synthetic"},
        ],
    )
    _write_csv(
        base / "employee_skill_gaps.csv",
        ["employee_id", "job_role", "onet_soc_code", "missing_skill", "importance_score"],
        [
            {"employee_id": "1", "job_role": "Sales Executive", "onet_soc_code": "41-9031.00", "missing_skill": "SQL", "importance_score": "3.5"},
        ],
    )
    _write_csv(
        base / "employee_course_recommendations_v3.csv",
        ["employee_id", "recommended_course", "target_skill", "cosine_score", "importance_score", "weighted_score", "rank", "engine_version"],
        [
            {"employee_id": "1", "recommended_course": "Python 101", "target_skill": "Python", "cosine_score": "0.8", "importance_score": "4.0", "weighted_score": "0.78", "rank": "1", "engine_version": "v3"},
        ],
    )
    _write_csv(
        base / "engagement_data.csv",
        ["Employee ID", "Survey Date", "Engagement Score", "Satisfaction Score", "Work-Life Balance Score"],
        [
            {"Employee ID": "1", "Survey Date": "2026-01-01", "Engagement Score": "3", "Satisfaction Score": "4", "Work-Life Balance Score": "2"},
            {"Employee ID": "200", "Survey Date": "2026-01-02", "Engagement Score": "5", "Satisfaction Score": "5", "Work-Life Balance Score": "4"},
        ],
    )
    _write_csv(
        base / "performance_history.csv",
        ["Employee ID", "Performance Score", "Current Employee Rating", "Training Date", "Training Program Name", "Training Type", "Training Outcome", "Training Duration(Days)", "Training Cost"],
        [
            {"Employee ID": "1", "Performance Score": "Exceeds", "Current Employee Rating": "4", "Training Date": "2026-01-01", "Training Program Name": "Leadership", "Training Type": "Internal", "Training Outcome": "Passed", "Training Duration(Days)": "3", "Training Cost": "100.0"},
        ],
    )
    return base


@pytest.fixture
def importer_db(tmp_path):
    engine = create_db_engine(database_url=f"sqlite:///{tmp_path / 'imp.db'}", app_env="test")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    yield engine, factory
    engine.dispose()


def _all_table_counts(engine):
    insp = inspect(engine)
    counts = {}
    with engine.connect() as conn:
        for t in sorted(insp.get_table_names()):
            counts[t] = conn.exec_driver_sql(f"SELECT COUNT(*) FROM {t}").scalar_one()
    return counts


def test_dry_run_leaves_every_table_empty_and_matches_real_import(tmp_path, importer_db):
    engine, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")

    with db_session(factory) as session:
        dry_summary = import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=True)

    assert dry_summary.dry_run is True
    assert dry_summary.rejections == []
    assert all(c == 0 for c in _all_table_counts(engine).values())

    with db_session(factory) as session:
        real_summary = import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
        session.commit()

    assert real_summary.to_dict()["totals"] == dry_summary.to_dict()["totals"]


def test_first_import_inserts_and_second_import_is_idempotent(tmp_path, importer_db):
    _, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")

    with db_session(factory) as session:
        s1 = import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
        session.commit()
    assert s1.to_dict()["totals"]["inserted"] > 0

    with db_session(factory) as session:
        s2 = import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
        session.commit()
    assert s2.to_dict()["totals"]["inserted"] == 0
    assert s2.to_dict()["totals"]["updated"] == 0


def test_employee_onet_soc_code_is_not_inferred_from_skill_gaps(tmp_path, importer_db):
    _, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")

    with db_session(factory) as session:
        import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
        session.commit()

    with db_session(factory) as session:
        emp = session.query(models.Employee).filter_by(employee_id=1).one()
        assert emp.onet_soc_code is None  # employees.csv does not supply onet_soc_code


def test_changed_source_updates_non_null_and_preserves_existing_on_null(tmp_path, importer_db):
    _, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")

    with db_session(factory) as session:
        import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
        session.commit()

    _write_csv(
        src / "employees.csv",
        ["EmployeeNumber", "Department", "JobRole", "Age", "MonthlyIncome", "OverTime", "Gender"],
        [
            {"EmployeeNumber": "1", "Department": "Sales", "JobRole": "Sales Executive", "Age": "35", "MonthlyIncome": "6500", "OverTime": "", "Gender": "Female"},
        ],
    )
    with db_session(factory) as session:
        summary = import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
        session.commit()

    emp_stat = next(s for s in summary.stats if s.table == "employees")
    assert emp_stat.updated == 1
    with db_session(factory) as session:
        emp = session.query(models.Employee).filter_by(employee_id=1).one()
        assert emp.monthly_income == 6500
        assert emp.over_time == "Yes"
        assert emp.gender == "Female"


def test_duplicate_natural_keys_rejected_and_roll_back_on_real_import(tmp_path, importer_db):
    engine, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")
    _write_csv(
        src / "employees.csv",
        ["EmployeeNumber", "Department", "JobRole", "Age", "MonthlyIncome", "OverTime", "Gender"],
        [
            {"EmployeeNumber": "1", "Department": "Sales", "JobRole": "Sales Executive", "Age": "35", "MonthlyIncome": "5000", "OverTime": "Yes", "Gender": ""},
            {"EmployeeNumber": "1", "Department": "Sales", "JobRole": "Sales Executive", "Age": "40", "MonthlyIncome": "9999", "OverTime": "No", "Gender": "Male"},
        ],
    )

    with pytest.raises(ImportValidationError) as exc_info:
        with db_session(factory) as session:
            import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
            session.commit()

    assert any("Duplicate" in r.reason and r.source_file == "employees.csv" for r in exc_info.value.summary.rejections)
    assert all(c == 0 for c in _all_table_counts(engine).values())


def test_orphan_foreign_keys_rejected_and_roll_back(tmp_path, importer_db):
    engine, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")
    _write_csv(
        src / "employee_course_recommendations_v3.csv",
        ["employee_id", "recommended_course", "target_skill", "cosine_score", "importance_score", "weighted_score", "rank", "engine_version"],
        [
            {"employee_id": "1", "recommended_course": "Missing Course", "target_skill": "SQL", "cosine_score": "0.7", "importance_score": "3.5", "weighted_score": "0.68", "rank": "1", "engine_version": "v3"},
        ],
    )

    with pytest.raises(ImportValidationError) as exc_info:
        with db_session(factory) as session:
            import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
            session.commit()

    assert any("Orphan" in r.reason for r in exc_info.value.summary.rejections)
    assert all(c == 0 for c in _all_table_counts(engine).values())


def test_null_values_preserved_and_survey_isolated(tmp_path, importer_db):
    _, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")

    with db_session(factory) as session:
        import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
        session.commit()

    with db_session(factory) as session:
        emp = session.query(models.Employee).filter_by(employee_id=1).one()
        assert emp.gender is None
        assert session.query(models.SurveyEngagementRecord).count() == 2
        assert session.query(models.SurveyPerformanceRecord).count() == 1


def test_missing_optional_prediction_log_handled_safely(tmp_path, importer_db):
    _, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")

    with db_session(factory) as session:
        summary = import_all_csvs(
            session,
            source_dir=src,
            prediction_log_path=tmp_path / "does_not_exist.csv",
            dry_run=False,
        )
        session.commit()

    pred_stat = next(s for s in summary.stats if s.table == "prediction_logs")
    assert pred_stat.missing_file is True
    assert pred_stat.rejected == 0


def test_unexpected_exception_rolls_back_entire_import(tmp_path, importer_db):
    engine, factory = importer_db
    src = _create_clean_fixture_dir(tmp_path / "csvs")
    _write_csv(src / "courses.csv", ["bad_header"], [{"bad_header": "oops"}])

    with pytest.raises(ValueError, match="missing required columns"):
        with db_session(factory) as session:
            import_all_csvs(session, source_dir=src, prediction_log_path=None, dry_run=False)
            session.commit()

    assert all(c == 0 for c in _all_table_counts(engine).values())
