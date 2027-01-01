"""Database-backed dashboard & career-path helpers for Streamlit (zero CSV access).

Keeps SQL/ORM queries strictly out of `frontend/app.py` while propagating the
verified `Principal` and enforcing Phase 2 RBAC on every operation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import EmployeeSkill, EmployeeSkillGap, Role, RoleSkill, Skill
from app.repositories import course_repo, skill_repo
from app.security.auth import Principal
from app.security.rbac import (
    Permission,
    require_employee_access,
    require_permission,
)


def list_target_roles_db(db: Session, principal: Principal, limit: int = 200) -> List[Dict[str, str]]:
    """Return available target roles for career-path simulation from `roles`."""
    require_permission(principal, Permission.CAREER_SIMULATE)
    roles: List[Role] = []
    offset = 0
    while True:
        batch = skill_repo.list_roles(db, principal, limit=limit, offset=offset)
        if not batch:
            break
        roles.extend(batch)
        if len(batch) < limit:
            break
        offset += limit
    return sorted(
        [{"onet_soc_code": r.onet_soc_code, "role_title": r.role_title} for r in roles],
        key=lambda item: item["role_title"],
    )


def build_org_gap_analytics_db(db: Session, principal: Principal) -> List[Dict[str, object]]:
    """Compute org-wide skill demand vs availability strictly from SQL tables."""
    require_permission(principal, Permission.DASHBOARD_READ)

    emp_roles = db.execute(
        select(EmployeeSkillGap.employee_id, EmployeeSkillGap.onet_soc_code)
        .where(EmployeeSkillGap.onet_soc_code.is_not(None))
        .distinct()
    ).all()

    role_skill_rows = db.execute(
        select(RoleSkill.onet_soc_code, Skill.name)
        .join(Skill, RoleSkill.skill_id == Skill.id)
    ).all()
    skills_by_role: Dict[str, List[str]] = {}
    for onet_code, skill_name in role_skill_rows:
        skills_by_role.setdefault(onet_code, []).append(skill_name)

    required_counts: Dict[str, int] = {}
    for _emp_id, onet_code in emp_roles:
        for skill_name in skills_by_role.get(onet_code, []):
            required_counts[skill_name] = required_counts.get(skill_name, 0) + 1

    avail_rows = db.execute(
        select(Skill.name, func.count(EmployeeSkill.id))
        .join(Skill, EmployeeSkill.skill_id == Skill.id)
        .group_by(Skill.name)
    ).all()
    available_counts = {name: int(cnt) for name, cnt in avail_rows}

    rows: List[Dict[str, object]] = []
    for skill_name, required in required_counts.items():
        available = available_counts.get(skill_name, 0)
        gap = max(required - available, 0)
        rows.append(
            {
                "skill": skill_name,
                "Required": int(required),
                "Available": int(available),
                "Gap": int(gap),
                "Reskill (60%)": int(round(gap * 0.6)),
                "Hire externally (40%)": int(round(gap * 0.4)),
            }
        )
    rows.sort(key=lambda r: int(r["Gap"]), reverse=True)
    return rows


def get_employee_current_role_db(
    db: Session,
    employee_id: int,
    principal: Principal,
) -> Tuple[Optional[str], Optional[str]]:
    """Return (job_role, onet_soc_code) for an authorized employee from SQL."""
    require_permission(principal, Permission.EMPLOYEE_READ)
    require_employee_access(principal, employee_id)

    gaps = skill_repo.get_employee_skill_gaps(db, employee_id, principal)
    if not gaps:
        return None, None
    onet = gaps[0].onet_soc_code
    role_title: Optional[str] = None
    if onet:
        role_obj = db.scalars(select(Role).where(Role.onet_soc_code == onet)).first()
        role_title = role_obj.role_title if role_obj else None
    return role_title, onet


def get_employee_readiness_and_courses_db(
    db: Session,
    employee_id: int,
    principal: Principal,
) -> Dict[str, object]:
    """Compute weighted role readiness today/after courses and course details from SQL."""
    require_permission(principal, Permission.EMPLOYEE_READ)
    require_employee_access(principal, employee_id)

    gaps = skill_repo.get_employee_skill_gaps(db, employee_id, principal)
    emp_skills = skill_repo.get_employee_skills(db, employee_id, principal)
    recs = course_repo.get_employee_recommendations(db, employee_id, principal)

    current_skill_names = {s.skill.name for s in emp_skills}
    course_details = [
        {
            "course_title": r.course.course_title,
            "target_skill": r.course.target_skill,
            "difficulty": r.course.difficulty,
        }
        for r in recs
        if r.course is not None
    ]

    readiness_today = 0.0
    projected_readiness = 0.0
    onet_code = gaps[0].onet_soc_code if gaps else None
    if onet_code:
        required_rows = db.execute(
            select(Skill.name, RoleSkill.relevance_score)
            .join(Skill, RoleSkill.skill_id == Skill.id)
            .where(RoleSkill.onet_soc_code == onet_code)
        ).all()
        total_req = sum(float(rel) for _, rel in required_rows)
        if total_req > 0:
            matched = sum(
                float(rel) for name, rel in required_rows if name in current_skill_names
            )
            readiness_today = matched / total_req * 100.0
            rel_by_name = {name: float(rel) for name, rel in required_rows}
            projected_matched = matched + sum(
                rel_by_name[d["target_skill"]]
                for d in course_details
                if d["target_skill"] in rel_by_name and d["target_skill"] not in current_skill_names
            )
            projected_readiness = min(projected_matched / total_req * 100.0, 100.0)

    return {
        "readiness_today": float(readiness_today),
        "projected_readiness": float(projected_readiness),
        "course_details": course_details,
    }


def compute_target_role_readiness_db(
    db: Session,
    employee_id: int,
    target_onet: str,
    principal: Principal,
) -> Dict[str, object]:
    """Simulate readiness for moving an authorized employee into a target O*NET role."""
    require_permission(principal, Permission.CAREER_SIMULATE)
    require_employee_access(principal, employee_id)

    target_role = db.scalars(select(Role).where(Role.onet_soc_code == target_onet)).first()
    if target_role is None:
        return {"error": f"Target role {target_onet} was not found."}

    current_role_name, current_onet = get_employee_current_role_db(db, employee_id, principal)
    current_skills = {s.skill.name for s in skill_repo.get_employee_skills(db, employee_id, principal)}

    required_rows = db.execute(
        select(Skill.name, RoleSkill.relevance_score)
        .join(Skill, RoleSkill.skill_id == Skill.id)
        .where(RoleSkill.onet_soc_code == target_onet)
    ).all()
    if not required_rows:
        return {"error": f"No skill requirements are available for target O*NET code {target_onet}."}

    total_required = sum(float(rel) for _, rel in required_rows)
    matched = sum(float(rel) for name, rel in required_rows if name in current_skills)
    readiness_today = (matched / total_required * 100.0) if total_required > 0 else 0.0

    missing_sorted = sorted(
        [(name, float(rel)) for name, rel in required_rows if name not in current_skills],
        key=lambda item: item[1],
        reverse=True,
    )[:3]
    projected_gain = sum(rel for _, rel in missing_sorted)
    projected_after = (
        min((matched + projected_gain) / total_required * 100.0, 100.0)
        if total_required > 0
        else 0.0
    )

    return {
        "employee_id": employee_id,
        "current_role": current_role_name,
        "current_onet": current_onet,
        "target_role": target_role.role_title,
        "target_onet": target_onet,
        "readiness_today": float(readiness_today),
        "projected_after": float(projected_after),
        "current_skill_count": len(current_skills),
        "required_skill_count": len(required_rows),
        "missing_skill_count": len(missing_sorted),
        "missing_skills": [name for name, _ in missing_sorted],
        "missing_skill_importance": [rel for _, rel in missing_sorted],
    }
