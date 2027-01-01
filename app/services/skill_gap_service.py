import os
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import EmployeeSkillGap, Skill
from app.repositories import skill_repo
from app.security.auth import Principal
from app.security.rbac import Permission, require_permission

ORG_GAP_PATH = os.path.join("data", "processed", "org_skill_gaps.csv")
EMPLOYEE_GAP_PATH = os.path.join("data", "processed", "employee_skill_gaps.csv")


def _gap_severity(missing_count: int) -> str:
    if missing_count >= 100:
        return "HIGH"
    if missing_count >= 50:
        return "MEDIUM"
    return "LOW"


def get_org_skill_gaps_summary_db(db: Session, principal: Principal) -> dict:
    """Aggregate org-wide skill gap severity distribution from the database."""
    require_permission(principal, Permission.DASHBOARD_READ)
    rows = db.execute(
        select(func.count(EmployeeSkillGap.id)).group_by(EmployeeSkillGap.skill_id)
    ).all()
    severity_counts: dict = {}
    for (missing_count,) in rows:
        sev = _gap_severity(int(missing_count))
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
    return {
        "total_unique_missing_skills": len(rows),
        "severity_distribution": severity_counts,
    }


def get_org_avg_skill_gap_count_db(db: Session, principal: Principal) -> float:
    """Return average missing skills per employee from the database."""
    require_permission(principal, Permission.DASHBOARD_READ)
    counts = db.execute(
        select(func.count(EmployeeSkillGap.id)).group_by(EmployeeSkillGap.employee_id)
    ).all()
    if not counts:
        return 0.0
    return float(sum(c[0] for c in counts) / len(counts))


def get_top_missing_skills_db(db: Session, principal: Principal, limit: int = 15) -> list:
    """Return top missing skills from skill_repo with severity labels."""
    items = skill_repo.get_org_top_missing_skills(db, principal, limit=limit)
    return [
        {
            "skill": item["skill"],
            "missing_count": item["missing_count"],
            "avg_importance_score": item["avg_importance_score"],
            "severity": _gap_severity(item["missing_count"]),
        }
        for item in items
    ]


def get_employee_skill_gaps_db(db: Session, employee_id: int, principal: Principal) -> list:
    """Return RBAC-scoped skill gaps for one employee from skill_repo."""
    gaps = skill_repo.get_employee_skill_gaps(db, employee_id, principal)
    return [
        {
            "skill": gap.skill.name,
            "importance_score": float(gap.importance_score),
        }
        for gap in gaps
    ]

def get_org_skill_gaps_summary() -> dict:
    """
    Returns counts of HIGH, MEDIUM, and LOW severity gaps in the organization.
    Supports both legacy `skill` and current `missing_skill` schema names.
    """
    if not os.path.exists(ORG_GAP_PATH):
        return {}

    df = pd.read_csv(ORG_GAP_PATH)
    if "severity" not in df.columns:
        return {
            "total_unique_missing_skills": 0,
            "severity_distribution": {},
        }

    severity_counts = df["severity"].value_counts().to_dict()
    return {
        "total_unique_missing_skills": int(df.shape[0]),
        "severity_distribution": severity_counts,
    }

def get_org_avg_skill_gap_count() -> float:
    """
    Returns the average skill gap count per employee across the organization.
    """
    if not os.path.exists(EMPLOYEE_GAP_PATH):
        return 0.0
        
    df = pd.read_csv(EMPLOYEE_GAP_PATH)
    gap_counts = df.groupby("employee_id").size()
    return float(gap_counts.mean())

def get_top_missing_skills(limit: int = 15) -> list:
    """
    Returns the top organizational missing skills sorted by frequency.
    Supports both legacy `skill` and current `missing_skill` schema names.
    """
    if not os.path.exists(ORG_GAP_PATH):
        return []

    df = pd.read_csv(ORG_GAP_PATH)
    if "missing_count" not in df.columns:
        return []

    label_col = "missing_skill" if "missing_skill" in df.columns else "skill"
    df_sorted = df.sort_values(by="missing_count", ascending=False).head(limit)

    result = []
    for _, row in df_sorted.iterrows():
        result.append({
            "skill": row[label_col],
            "missing_count": int(row["missing_count"]),
            "avg_importance_score": float(row["avg_importance_score"]),
            "severity": row["severity"],
        })

    return result

def get_employee_skill_gaps(employee_id: int) -> list:
    """
    Returns the specific skill gaps and importance scores for a single employee.
    """
    if not os.path.exists(EMPLOYEE_GAP_PATH):
        return []
        
    df = pd.read_csv(EMPLOYEE_GAP_PATH)
    df_emp = df[df["employee_id"] == employee_id]
    
    result = []
    for idx, row in df_emp.iterrows():
        result.append({
            "skill": row["missing_skill"],
            "importance_score": float(row["importance_score"])
        })
        
    return result
