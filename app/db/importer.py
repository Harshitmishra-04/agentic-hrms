"""Repeatable, transactional CSV-to-database importer for Agentic HRMS.

Usage:
    python -m app.db.importer --dry-run
    python -m app.db.importer [--source-dir data/processed] [--prediction-log data/predictions/prediction_log.csv]
    python -m app.db.importer --database-url sqlite:///./data/app.db

Design guarantees:
  - Imports ONLY the Phase 3A approved CSV datasets (never `employee_recommendations_pivoted_v3.csv`,
    `org_skill_gaps.csv`, or offline notebook/training CSVs).
  - Preserves original employee IDs and NEVER joins the unrelated 2,843-row survey cohort to `employees`.
  - Preserves genuine nulls; never overwrites existing non-null DB values with null/empty source values.
  - Rejects duplicate keys within a CSV, invalid types/ranges, and orphan foreign keys with file/row details.
  - Runs inside a single database transaction: `--dry-run` rolls back completely; errors roll back completely.
  - Never truncates or deletes existing database records.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.config import DatabaseConfigError, _redact_url
from app.db.models import (
    Course,
    CourseRecommendation,
    Department,
    Employee,
    EmployeeAttritionScore,
    EmployeeSkill,
    EmployeeSkillGap,
    PredictionLog,
    Role,
    RoleSkill,
    Skill,
    SurveyEngagementRecord,
    SurveyPerformanceRecord,
)
from app.db.session import create_db_engine, db_session
from sqlalchemy.orm import sessionmaker

DEFAULT_PROCESSED_DIR = Path("data") / "processed"
DEFAULT_PREDICTION_LOG = Path("data") / "predictions" / "prediction_log.csv"
DEFAULT_METADATA_PATH = Path("models") / "v1" / "metadata.json"
VALID_RISK_BUCKETS = frozenset({"Low", "Medium", "High"})


class ImportValidationError(RuntimeError):
    """Raised on non-dry-run import when validation rejects any row (all-or-nothing rollback)."""

    def __init__(self, summary: "ImportSummary"):
        self.summary = summary
        super().__init__(
            f"Import aborted and rolled back: {len(summary.rejections)} row(s) rejected."
        )


@dataclass
class RejectedRow:
    source_file: str
    row_number: int
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "row_number": self.row_number,
            "reason": self.reason,
        }


@dataclass
class TableStats:
    source_file: str
    table: str
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    rejected: int = 0
    missing_file: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "table": self.table,
            "inserted": self.inserted,
            "updated": self.updated,
            "skipped": self.skipped,
            "rejected": self.rejected,
            "missing_file": self.missing_file,
        }


@dataclass
class ImportSummary:
    dry_run: bool
    stats: List[TableStats] = field(default_factory=list)
    rejections: List[RejectedRow] = field(default_factory=list)

    def get_or_add(self, source_file: str, table: str) -> TableStats:
        for s in self.stats:
            if s.source_file == source_file and s.table == table:
                return s
        s = TableStats(source_file=source_file, table=table)
        self.stats.append(s)
        return s

    def reject(self, stat: TableStats, row_number: int, reason: str) -> None:
        stat.rejected += 1
        self.rejections.append(
            RejectedRow(source_file=stat.source_file, row_number=row_number, reason=reason)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "totals": {
                "inserted": sum(s.inserted for s in self.stats),
                "updated": sum(s.updated for s in self.stats),
                "skipped": sum(s.skipped for s in self.stats),
                "rejected": sum(s.rejected for s in self.stats),
            },
            "tables": [s.to_dict() for s in self.stats],
            "rejection_count": len(self.rejections),
            "sample_rejections": [r.to_dict() for r in self.rejections[:25]],
        }


# --- Parsing & conversion helpers ---


def _clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "null", "none"}:
        return None
    return text


def _parse_int(value: Any) -> Optional[int]:
    text = _clean_str(value)
    if text is None:
        return None
    try:
        # Handle "1.0" style floats cleanly without silently truncating "1.5"
        f = float(text)
        if not math.isfinite(f) or not f.is_integer():
            raise ValueError(f"Non-integer value: {text}")
        return int(f)
    except ValueError as exc:
        raise ValueError(f"Invalid integer '{text}'") from exc


def _parse_float(value: Any) -> Optional[float]:
    text = _clean_str(value)
    if text is None:
        return None
    try:
        f = float(text)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float: {text}")
        return f
    except ValueError as exc:
        raise ValueError(f"Invalid float '{text}'") from exc


def _parse_timestamp(value: Any) -> datetime:
    text = _clean_str(value)
    if text is None:
        raise ValueError("Missing timestamp")
    normalized = text.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _load_csv_rows(path: Path, required_columns: Sequence[str]) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        missing = [col for col in required_columns if col not in headers]
        if missing:
            raise ValueError(f"{path.name} is missing required columns: {missing}")
        return list(reader)


def _apply_updates(obj: Any, incoming: Dict[str, Any]) -> bool:
    """Update only non-null incoming fields that differ from existing values."""
    changed = False
    for attr, new_val in incoming.items():
        if new_val is None:
            continue
        current = getattr(obj, attr)
        if isinstance(new_val, float) and isinstance(current, float):
            if math.isclose(current, new_val, rel_tol=1e-12, abs_tol=1e-12):
                continue
        elif current == new_val:
            continue
        setattr(obj, attr, new_val)
        changed = True
    return changed


def _load_model_version(metadata_path: Path = DEFAULT_METADATA_PATH) -> str:
    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            ver = _clean_str(data.get("version"))
            if ver:
                return ver
        except Exception:
            pass
    return "unknown"


# --- Individual table importers (executed in FK dependency order) ---


def _import_roles(session: Session, path: Path, summary: ImportSummary) -> Dict[str, Role]:
    stat = summary.get_or_add(path.name, "roles")
    existing_by_code = {r.onet_soc_code: r for r in session.scalars(select(Role)).all()}
    existing_role_ids = {r.role_id for r in existing_by_code.values()}
    if not path.exists():
        stat.missing_file = True
        return existing_by_code

    rows = _load_csv_rows(path, ["role_id", "onet_soc_code", "role_title", "role_description"])
    seen_codes: Set[str] = set()
    seen_role_ids: Set[str] = set()
    for idx, row in enumerate(rows, start=2):
        code = _clean_str(row.get("onet_soc_code"))
        role_id = _clean_str(row.get("role_id"))
        title = _clean_str(row.get("role_title"))
        desc = _clean_str(row.get("role_description"))
        if not code or not role_id or not title:
            summary.reject(stat, idx, "Missing required role_id, onet_soc_code, or role_title")
            continue
        if code in seen_codes or role_id in seen_role_ids:
            summary.reject(stat, idx, f"Duplicate role key in CSV ({code}, {role_id})")
            continue
        seen_codes.add(code)
        seen_role_ids.add(role_id)

        existing = existing_by_code.get(code)
        if existing is None:
            if role_id in existing_role_ids:
                summary.reject(stat, idx, f"Conflicting role_id '{role_id}' already assigned to another code")
                continue
            obj = Role(role_id=role_id, onet_soc_code=code, role_title=title, role_description=desc)
            session.add(obj)
            existing_by_code[code] = obj
            existing_role_ids.add(role_id)
            stat.inserted += 1
        else:
            if _apply_updates(existing, {"role_title": title, "role_description": desc}):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()
    return existing_by_code


def _get_or_create_skill(
    session: Session,
    cache: Dict[str, Skill],
    skill_stat: TableStats,
    name: str,
    onet_family: Optional[str] = None,
) -> Skill:
    existing = cache.get(name)
    if existing is not None:
        if onet_family is not None and existing.onet_family is None:
            existing.onet_family = onet_family
            skill_stat.updated += 1
        else:
            skill_stat.skipped += 1
        return existing
    obj = Skill(name=name, onet_family=onet_family)
    session.add(obj)
    session.flush()
    cache[name] = obj
    skill_stat.inserted += 1
    return obj


def _import_role_skills(
    session: Session,
    path: Path,
    summary: ImportSummary,
    roles_by_code: Dict[str, Role],
    skills_cache: Dict[str, Skill],
) -> None:
    stat = summary.get_or_add(path.name, "role_skills")
    skill_stat = summary.get_or_add(path.name, "skills")
    if not path.exists():
        stat.missing_file = True
        return

    rows = _load_csv_rows(path, ["O*NET-SOC Code", "Skill Name", "Relevance Score", "Skill Type"])
    existing = {
        (rs.onet_soc_code, rs.skill_id): rs
        for rs in session.scalars(select(RoleSkill)).all()
    }
    seen: Set[Tuple[str, int]] = set()
    for idx, row in enumerate(rows, start=2):
        code = _clean_str(row.get("O*NET-SOC Code"))
        skill_name = _clean_str(row.get("Skill Name"))
        skill_type = _clean_str(row.get("Skill Type"))
        try:
            relevance = _parse_float(row.get("Relevance Score"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        if not code or not skill_name or not skill_type or relevance is None:
            summary.reject(stat, idx, "Missing required role_skills field")
            continue
        if relevance < 0.0:
            summary.reject(stat, idx, f"Negative relevance_score: {relevance}")
            continue
        if code not in roles_by_code:
            summary.reject(stat, idx, f"Orphan onet_soc_code '{code}'")
            continue

        skill = _get_or_create_skill(session, skills_cache, skill_stat, skill_name)
        key = (code, skill.id)
        if key in seen:
            summary.reject(stat, idx, f"Duplicate (onet_soc_code, skill) in CSV: ({code}, {skill_name})")
            continue
        seen.add(key)

        cur = existing.get(key)
        if cur is None:
            obj = RoleSkill(
                onet_soc_code=code,
                skill_id=skill.id,
                relevance_score=relevance,
                skill_type=skill_type,
            )
            session.add(obj)
            existing[key] = obj
            stat.inserted += 1
        else:
            if _apply_updates(cur, {"relevance_score": relevance, "skill_type": skill_type}):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()


def _import_courses(session: Session, path: Path, summary: ImportSummary) -> Dict[str, Course]:
    stat = summary.get_or_add(path.name, "courses")
    existing = {c.course_title: c for c in session.scalars(select(Course)).all()}
    if not path.exists():
        stat.missing_file = True
        return existing

    rows = _load_csv_rows(path, ["course_title", "target_skill", "difficulty", "duration_days"])
    seen: Set[str] = set()
    for idx, row in enumerate(rows, start=2):
        title = _clean_str(row.get("course_title"))
        target_skill = _clean_str(row.get("target_skill"))
        difficulty = _clean_str(row.get("difficulty"))
        try:
            duration_days = _parse_int(row.get("duration_days"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        if not title or not target_skill or not difficulty or duration_days is None:
            summary.reject(stat, idx, "Missing required course field")
            continue
        if duration_days <= 0:
            summary.reject(stat, idx, f"Invalid duration_days: {duration_days}")
            continue
        if title in seen:
            summary.reject(stat, idx, f"Duplicate course_title in CSV: '{title}'")
            continue
        seen.add(title)

        cur = existing.get(title)
        if cur is None:
            obj = Course(
                course_title=title,
                target_skill=target_skill,
                difficulty=difficulty,
                duration_days=duration_days,
            )
            session.add(obj)
            existing[title] = obj
            stat.inserted += 1
        else:
            if _apply_updates(
                cur,
                {
                    "target_skill": target_skill,
                    "difficulty": difficulty,
                    "duration_days": duration_days,
                },
            ):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()
    return existing


def _import_employees(
    session: Session,
    path: Path,
    summary: ImportSummary,
    roles_by_code: Dict[str, Role],
) -> Set[int]:
    stat = summary.get_or_add(path.name, "employees")
    dept_stat = summary.get_or_add(path.name, "departments")
    depts_by_name = {d.name: d for d in session.scalars(select(Department)).all()}
    existing = {e.employee_id: e for e in session.scalars(select(Employee)).all()}
    if not path.exists():
        stat.missing_file = True
        return set(existing.keys())

    rows = _load_csv_rows(path, ["EmployeeNumber", "Department", "JobRole", "Age"])
    seen_ids: Set[int] = set()
    int_fields = {
        "DailyRate": "daily_rate",
        "DistanceFromHome": "distance_from_home",
        "Education": "education",
        "EnvironmentSatisfaction": "environment_satisfaction",
        "HourlyRate": "hourly_rate",
        "JobInvolvement": "job_involvement",
        "JobLevel": "job_level",
        "JobSatisfaction": "job_satisfaction",
        "MonthlyIncome": "monthly_income",
        "MonthlyRate": "monthly_rate",
        "NumCompaniesWorked": "num_companies_worked",
        "PercentSalaryHike": "percent_salary_hike",
        "PerformanceRating": "performance_rating",
        "RelationshipSatisfaction": "relationship_satisfaction",
        "StockOptionLevel": "stock_option_level",
        "TotalWorkingYears": "total_working_years",
        "TrainingTimesLastYear": "training_times_last_year",
        "WorkLifeBalance": "work_life_balance",
        "YearsAtCompany": "years_at_company",
        "YearsInCurrentRole": "years_in_current_role",
        "YearsSinceLastPromotion": "years_since_last_promotion",
        "YearsWithCurrManager": "years_with_curr_manager",
    }
    str_fields = {
        "Attrition": "attrition",
        "BusinessTravel": "business_travel",
        "EducationField": "education_field",
        "Gender": "gender",
        "MaritalStatus": "marital_status",
        "OverTime": "over_time",
    }

    for idx, row in enumerate(rows, start=2):
        try:
            emp_id = _parse_int(row.get("EmployeeNumber"))
            age = _parse_int(row.get("Age"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        dept_name = _clean_str(row.get("Department"))
        job_role = _clean_str(row.get("JobRole"))
        if emp_id is None or emp_id <= 0 or age is None or not dept_name or not job_role:
            summary.reject(stat, idx, "Missing required employee field (EmployeeNumber, Department, JobRole, Age)")
            continue
        if age < 18 or age > 100:
            summary.reject(stat, idx, f"Invalid age {age} (must be 18-100)")
            continue
        if emp_id in seen_ids:
            summary.reject(stat, idx, f"Duplicate EmployeeNumber in CSV: {emp_id}")
            continue
        seen_ids.add(emp_id)

        # Read onet_soc_code ONLY from employees.csv itself; never infer from skill gaps.
        onet_code = _clean_str(row.get("onet_soc_code")) if "onet_soc_code" in row else None
        if onet_code is not None and onet_code not in roles_by_code:
            summary.reject(stat, idx, f"Orphan onet_soc_code '{onet_code}'")
            continue

        payload: Dict[str, Any] = {
            "job_role": job_role,
            "age": age,
            "onet_soc_code": onet_code,
        }
        parse_err: Optional[str] = None
        for csv_col, attr in int_fields.items():
            if csv_col in row:
                try:
                    payload[attr] = _parse_int(row.get(csv_col))
                except ValueError as exc:
                    parse_err = f"{csv_col}: {exc}"
                    break
        if parse_err:
            summary.reject(stat, idx, parse_err)
            continue
        for csv_col, attr in str_fields.items():
            if csv_col in row:
                payload[attr] = _clean_str(row.get(csv_col))

        dept = depts_by_name.get(dept_name)
        if dept is None:
            dept = Department(name=dept_name)
            session.add(dept)
            session.flush()
            depts_by_name[dept_name] = dept
            dept_stat.inserted += 1
        else:
            dept_stat.skipped += 1
        payload["department_id"] = dept.id

        cur = existing.get(emp_id)
        if cur is None:
            obj = Employee(employee_id=emp_id, **payload)
            session.add(obj)
            existing[emp_id] = obj
            stat.inserted += 1
        else:
            if _apply_updates(cur, payload):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()
    return set(existing.keys())


def _import_attrition_scores(
    session: Session,
    path: Path,
    summary: ImportSummary,
    valid_employee_ids: Set[int],
    model_version: str,
) -> None:
    """Import ONLY attrition_probability and risk_bucket (ignore engagement columns)."""
    stat = summary.get_or_add(path.name, "employee_attrition_scores")
    if not path.exists():
        stat.missing_file = True
        return

    rows = _load_csv_rows(path, ["employee_id", "attrition_probability", "risk_bucket"])
    existing = {s.employee_id: s for s in session.scalars(select(EmployeeAttritionScore)).all()}
    seen: Set[int] = set()
    for idx, row in enumerate(rows, start=2):
        try:
            emp_id = _parse_int(row.get("employee_id"))
            prob = _parse_float(row.get("attrition_probability"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        bucket = _clean_str(row.get("risk_bucket"))
        if emp_id is None or prob is None or bucket is None:
            summary.reject(stat, idx, "Missing required attrition score field")
            continue
        if emp_id not in valid_employee_ids:
            summary.reject(stat, idx, f"Orphan employee_id {emp_id}")
            continue
        if not (0.0 <= prob <= 1.0):
            summary.reject(stat, idx, f"Probability out of range [0,1]: {prob}")
            continue
        if bucket not in VALID_RISK_BUCKETS:
            summary.reject(stat, idx, f"Invalid risk_bucket '{bucket}'")
            continue
        if emp_id in seen:
            summary.reject(stat, idx, f"Duplicate employee_id in CSV: {emp_id}")
            continue
        seen.add(emp_id)

        cur = existing.get(emp_id)
        if cur is None:
            obj = EmployeeAttritionScore(
                employee_id=emp_id,
                attrition_probability=prob,
                risk_bucket=bucket,
                model_version=model_version,
            )
            session.add(obj)
            existing[emp_id] = obj
            stat.inserted += 1
        else:
            if _apply_updates(
                cur,
                {
                    "attrition_probability": prob,
                    "risk_bucket": bucket,
                    "model_version": model_version,
                },
            ):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()


def _import_employee_skills(
    session: Session,
    path: Path,
    summary: ImportSummary,
    valid_employee_ids: Set[int],
    skills_cache: Dict[str, Skill],
) -> None:
    stat = summary.get_or_add(path.name, "employee_skills")
    skill_stat = summary.get_or_add(path.name, "skills")
    if not path.exists():
        stat.missing_file = True
        return

    rows = _load_csv_rows(path, ["employee_id", "current_skill", "source"])
    existing = {
        (es.employee_id, es.skill_id): es
        for es in session.scalars(select(EmployeeSkill)).all()
    }
    seen: Set[Tuple[int, int]] = set()
    for idx, row in enumerate(rows, start=2):
        try:
            emp_id = _parse_int(row.get("employee_id"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        skill_name = _clean_str(row.get("current_skill"))
        source = _clean_str(row.get("source")) or "unknown"
        if emp_id is None or not skill_name:
            summary.reject(stat, idx, "Missing required employee_id or current_skill")
            continue
        if emp_id not in valid_employee_ids:
            summary.reject(stat, idx, f"Orphan employee_id {emp_id}")
            continue

        skill = _get_or_create_skill(session, skills_cache, skill_stat, skill_name)
        key = (emp_id, skill.id)
        if key in seen:
            summary.reject(stat, idx, f"Duplicate (employee_id, skill) in CSV: ({emp_id}, {skill_name})")
            continue
        seen.add(key)

        cur = existing.get(key)
        if cur is None:
            obj = EmployeeSkill(employee_id=emp_id, skill_id=skill.id, source=source)
            session.add(obj)
            existing[key] = obj
            stat.inserted += 1
        else:
            if _apply_updates(cur, {"source": source}):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()


def _import_employee_skill_gaps(
    session: Session,
    path: Path,
    summary: ImportSummary,
    valid_employee_ids: Set[int],
    roles_by_code: Dict[str, Role],
    skills_cache: Dict[str, Skill],
) -> None:
    stat = summary.get_or_add(path.name, "employee_skill_gaps")
    skill_stat = summary.get_or_add(path.name, "skills")
    if not path.exists():
        stat.missing_file = True
        return

    rows = _load_csv_rows(path, ["employee_id", "onet_soc_code", "missing_skill", "importance_score"])
    existing = {
        (g.employee_id, g.skill_id): g
        for g in session.scalars(select(EmployeeSkillGap)).all()
    }
    seen: Set[Tuple[int, int]] = set()
    for idx, row in enumerate(rows, start=2):
        try:
            emp_id = _parse_int(row.get("employee_id"))
            importance = _parse_float(row.get("importance_score"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        skill_name = _clean_str(row.get("missing_skill"))
        onet_code = _clean_str(row.get("onet_soc_code"))
        if emp_id is None or not skill_name or importance is None:
            summary.reject(stat, idx, "Missing required employee_skill_gaps field")
            continue
        if emp_id not in valid_employee_ids:
            summary.reject(stat, idx, f"Orphan employee_id {emp_id}")
            continue
        if importance < 0.0:
            summary.reject(stat, idx, f"Negative importance_score: {importance}")
            continue
        if onet_code is not None and onet_code not in roles_by_code:
            summary.reject(stat, idx, f"Orphan onet_soc_code '{onet_code}'")
            continue

        skill = _get_or_create_skill(session, skills_cache, skill_stat, skill_name)
        key = (emp_id, skill.id)
        if key in seen:
            summary.reject(stat, idx, f"Duplicate (employee_id, missing_skill) in CSV: ({emp_id}, {skill_name})")
            continue
        seen.add(key)

        cur = existing.get(key)
        if cur is None:
            obj = EmployeeSkillGap(
                employee_id=emp_id,
                skill_id=skill.id,
                onet_soc_code=onet_code,
                importance_score=importance,
            )
            session.add(obj)
            existing[key] = obj
            stat.inserted += 1
        else:
            if _apply_updates(cur, {"onet_soc_code": onet_code, "importance_score": importance}):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()


def _import_course_recommendations(
    session: Session,
    path: Path,
    summary: ImportSummary,
    valid_employee_ids: Set[int],
    courses_by_title: Dict[str, Course],
) -> None:
    stat = summary.get_or_add(path.name, "course_recommendations")
    if not path.exists():
        stat.missing_file = True
        return

    rows = _load_csv_rows(
        path,
        [
            "employee_id",
            "recommended_course",
            "target_skill",
            "cosine_score",
            "importance_score",
            "weighted_score",
            "rank",
            "engine_version",
        ],
    )
    existing = {
        (r.employee_id, r.rank): r
        for r in session.scalars(select(CourseRecommendation)).all()
    }
    seen: Set[Tuple[int, int]] = set()
    for idx, row in enumerate(rows, start=2):
        try:
            emp_id = _parse_int(row.get("employee_id"))
            rank = _parse_int(row.get("rank"))
            cosine = _parse_float(row.get("cosine_score"))
            importance = _parse_float(row.get("importance_score"))
            weighted = _parse_float(row.get("weighted_score"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        course_title = _clean_str(row.get("recommended_course"))
        target_skill = _clean_str(row.get("target_skill"))
        engine_version = _clean_str(row.get("engine_version"))
        if (
            emp_id is None
            or rank is None
            or cosine is None
            or importance is None
            or weighted is None
            or not course_title
            or not target_skill
            or not engine_version
        ):
            summary.reject(stat, idx, "Missing required recommendation field")
            continue
        if emp_id not in valid_employee_ids:
            summary.reject(stat, idx, f"Orphan employee_id {emp_id}")
            continue
        course = courses_by_title.get(course_title)
        if course is None:
            summary.reject(stat, idx, f"Orphan course '{course_title}'")
            continue
        if rank < 1:
            summary.reject(stat, idx, f"Invalid rank {rank} (must be >= 1)")
            continue
        if not (-1.0 <= cosine <= 1.0):
            summary.reject(stat, idx, f"Invalid cosine_score {cosine} (must be in [-1,1])")
            continue
        key = (emp_id, rank)
        if key in seen:
            summary.reject(stat, idx, f"Duplicate (employee_id, rank) in CSV: {key}")
            continue
        seen.add(key)

        cur = existing.get(key)
        payload = {
            "course_id": course.id,
            "target_skill": target_skill,
            "cosine_score": cosine,
            "importance_score": importance,
            "weighted_score": weighted,
            "engine_version": engine_version,
        }
        if cur is None:
            obj = CourseRecommendation(employee_id=emp_id, rank=rank, **payload)
            session.add(obj)
            existing[key] = obj
            stat.inserted += 1
        else:
            if _apply_updates(cur, payload):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()


def _import_prediction_logs(
    session: Session,
    path: Optional[Path],
    summary: ImportSummary,
    valid_employee_ids: Set[int],
) -> None:
    """Optional runtime audit log importer (append-only, deduplicated by exact tuple)."""
    if path is None:
        return
    stat = summary.get_or_add(path.name, "prediction_logs")
    if not path.exists():
        stat.missing_file = True
        return

    rows = _load_csv_rows(path, ["timestamp", "employee_id", "model_version", "probability", "risk_level"])
    existing_keys = {
        (
            pl.timestamp.astimezone(timezone.utc).isoformat()
            if pl.timestamp.tzinfo
            else pl.timestamp.replace(tzinfo=timezone.utc).isoformat(),
            pl.employee_id,
            pl.model_version,
            round(pl.probability, 6),
            pl.risk_level,
        )
        for pl in session.scalars(select(PredictionLog)).all()
    }
    seen_keys: Set[Tuple[Any, ...]] = set()
    for idx, row in enumerate(rows, start=2):
        try:
            ts = _parse_timestamp(row.get("timestamp"))
            emp_id = _parse_int(row.get("employee_id"))
            prob = _parse_float(row.get("probability"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        model_version = _clean_str(row.get("model_version"))
        risk_level = _clean_str(row.get("risk_level"))
        if prob is None or not model_version or not risk_level:
            summary.reject(stat, idx, "Missing required prediction_log field")
            continue
        if not (0.0 <= prob <= 1.0):
            summary.reject(stat, idx, f"Probability out of range [0,1]: {prob}")
            continue
        if risk_level not in VALID_RISK_BUCKETS:
            summary.reject(stat, idx, f"Invalid risk_level '{risk_level}'")
            continue
        if emp_id is not None and emp_id not in valid_employee_ids:
            # Do not fabricate missing employee records; preserve log with null FK? No, reject orphan explicitly.
            summary.reject(stat, idx, f"Orphan employee_id {emp_id}")
            continue

        dedup_key = (ts.astimezone(timezone.utc).isoformat(), emp_id, model_version, round(prob, 6), risk_level)
        if dedup_key in seen_keys:
            summary.reject(stat, idx, "Duplicate prediction_log row in CSV")
            continue
        seen_keys.add(dedup_key)

        if dedup_key in existing_keys:
            stat.skipped += 1
        else:
            session.add(
                PredictionLog(
                    timestamp=ts,
                    employee_id=emp_id,
                    model_version=model_version,
                    probability=prob,
                    risk_level=risk_level,
                    requested_by_user=None,
                )
            )
            existing_keys.add(dedup_key)
            stat.inserted += 1
    session.flush()


def _import_survey_engagement(session: Session, path: Path, summary: ImportSummary) -> Set[int]:
    """Import isolated survey cohort engagement records (NO FK to `employees`)."""
    stat = summary.get_or_add(path.name, "survey_engagement_records")
    existing = {
        r.survey_employee_id: r for r in session.scalars(select(SurveyEngagementRecord)).all()
    }
    if not path.exists():
        stat.missing_file = True
        return set(existing.keys())

    rows = _load_csv_rows(
        path,
        ["Employee ID", "Survey Date", "Engagement Score", "Satisfaction Score", "Work-Life Balance Score"],
    )
    seen: Set[int] = set()
    for idx, row in enumerate(rows, start=2):
        try:
            survey_id = _parse_int(row.get("Employee ID"))
            eng = _parse_float(row.get("Engagement Score"))
            sat = _parse_float(row.get("Satisfaction Score"))
            wlb = _parse_float(row.get("Work-Life Balance Score"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        survey_date = _clean_str(row.get("Survey Date"))
        if survey_id is None or survey_id <= 0 or eng is None or sat is None or wlb is None:
            summary.reject(stat, idx, "Missing required survey engagement field")
            continue
        if survey_id in seen:
            summary.reject(stat, idx, f"Duplicate survey Employee ID in CSV: {survey_id}")
            continue
        seen.add(survey_id)

        cur = existing.get(survey_id)
        payload = {
            "survey_date": survey_date,
            "engagement_score": eng,
            "satisfaction_score": sat,
            "work_life_balance_score": wlb,
        }
        if cur is None:
            obj = SurveyEngagementRecord(survey_employee_id=survey_id, **payload)
            session.add(obj)
            existing[survey_id] = obj
            stat.inserted += 1
        else:
            if _apply_updates(cur, payload):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()
    return set(existing.keys())


def _import_survey_performance(
    session: Session,
    path: Path,
    summary: ImportSummary,
    valid_survey_ids: Set[int],
) -> None:
    """Import isolated survey cohort performance records (NO FK to `employees`)."""
    stat = summary.get_or_add(path.name, "survey_performance_records")
    if not path.exists():
        stat.missing_file = True
        return

    rows = _load_csv_rows(path, ["Employee ID"])
    existing = {
        r.survey_employee_id: r for r in session.scalars(select(SurveyPerformanceRecord)).all()
    }
    seen: Set[int] = set()
    for idx, row in enumerate(rows, start=2):
        try:
            survey_id = _parse_int(row.get("Employee ID"))
            rating = _parse_float(row.get("Current Employee Rating"))
            duration = _parse_int(row.get("Training Duration(Days)"))
            cost = _parse_float(row.get("Training Cost"))
        except ValueError as exc:
            summary.reject(stat, idx, str(exc))
            continue

        if survey_id is None or survey_id <= 0:
            summary.reject(stat, idx, "Missing or invalid survey Employee ID")
            continue
        if survey_id not in valid_survey_ids:
            summary.reject(stat, idx, f"Orphan survey Employee ID {survey_id}")
            continue
        if survey_id in seen:
            summary.reject(stat, idx, f"Duplicate survey Employee ID in CSV: {survey_id}")
            continue
        seen.add(survey_id)

        payload = {
            "performance_score": _clean_str(row.get("Performance Score")),
            "current_employee_rating": rating,
            "training_date": _clean_str(row.get("Training Date")),
            "training_program_name": _clean_str(row.get("Training Program Name")),
            "training_type": _clean_str(row.get("Training Type")),
            "training_outcome": _clean_str(row.get("Training Outcome")),
            "training_duration_days": duration,
            "training_cost": cost,
        }
        cur = existing.get(survey_id)
        if cur is None:
            obj = SurveyPerformanceRecord(survey_employee_id=survey_id, **payload)
            session.add(obj)
            existing[survey_id] = obj
            stat.inserted += 1
        else:
            if _apply_updates(cur, payload):
                stat.updated += 1
            else:
                stat.skipped += 1
    session.flush()


def import_all_csvs(
    session: Session,
    source_dir: Path = DEFAULT_PROCESSED_DIR,
    prediction_log_path: Optional[Path] = DEFAULT_PREDICTION_LOG,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    dry_run: bool = False,
) -> ImportSummary:
    """Run all Phase 3A approved CSV imports in FK order inside a transaction.

    The caller owns committing or rolling back the transaction unless `dry_run=True`,
    in which case this function always rolls back before returning.
    """
    summary = ImportSummary(dry_run=dry_run)
    model_version = _load_model_version(metadata_path)

    roles_by_code = _import_roles(session, source_dir / "role_reference.csv", summary)
    skills_cache = {s.name: s for s in session.scalars(select(Skill)).all()}

    _import_role_skills(
        session, source_dir / "role_skills.csv", summary, roles_by_code, skills_cache
    )
    courses_by_title = _import_courses(session, source_dir / "courses.csv", summary)

    valid_employee_ids = _import_employees(
        session, source_dir / "employees.csv", summary, roles_by_code
    )

    _import_attrition_scores(
        session,
        source_dir / "employee_intelligence.csv",
        summary,
        valid_employee_ids,
        model_version,
    )
    _import_employee_skills(
        session, source_dir / "employee_skills.csv", summary, valid_employee_ids, skills_cache
    )
    _import_employee_skill_gaps(
        session,
        source_dir / "employee_skill_gaps.csv",
        summary,
        valid_employee_ids,
        roles_by_code,
        skills_cache,
    )
    _import_course_recommendations(
        session,
        source_dir / "employee_course_recommendations_v3.csv",
        summary,
        valid_employee_ids,
        courses_by_title,
    )
    _import_prediction_logs(session, prediction_log_path, summary, valid_employee_ids)

    valid_survey_ids = _import_survey_engagement(
        session, source_dir / "engagement_data.csv", summary
    )
    _import_survey_performance(
        session, source_dir / "performance_history.csv", summary, valid_survey_ids
    )

    if dry_run:
        session.rollback()
        return summary

    if summary.rejections:
        session.rollback()
        raise ImportValidationError(summary)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Import approved Agentic HRMS CSVs into the database.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--prediction-log", type=Path, default=DEFAULT_PREDICTION_LOG)
    parser.add_argument("--database-url", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate and report without persisting changes.")
    args = parser.parse_args(argv)

    try:
        engine = create_db_engine(database_url=args.database_url)
    except DatabaseConfigError as exc:
        print(f"Database configuration error: {exc}", file=sys.stderr)
        return 1

    redacted = _redact_url(str(engine.url))
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    try:
        with db_session(factory) as session:
            summary = import_all_csvs(
                session,
                source_dir=args.source_dir,
                prediction_log_path=args.prediction_log,
                dry_run=args.dry_run,
            )
            if not args.dry_run:
                session.commit()
    except ImportValidationError as exc:
        print(json.dumps(exc.summary.to_dict(), indent=2), file=sys.stderr)
        print(f"Import rolled back on {redacted}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Import failed on {redacted} (rolled back): {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
