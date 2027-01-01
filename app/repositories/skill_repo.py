"""RBAC-scoped skills, role-skills, employee-skills, and skill-gaps repository."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.db.models import EmployeeSkill, EmployeeSkillGap, Role, RoleSkill, Skill
from app.repositories._common import (
    DEFAULT_LIMIT,
    employee_scope_clause,
    require_authenticated,
    validate_pagination,
)
from app.security.auth import Principal
from app.security.rbac import (
    Permission,
    require_employee_access,
    require_permission,
)


def list_roles(
    db: Session,
    principal: Optional[Principal],
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> List[Role]:
    """List O*NET reference roles with bounded pagination."""
    require_authenticated(principal)
    limit, offset = validate_pagination(limit, offset)
    stmt = select(Role).order_by(Role.onet_soc_code).limit(limit).offset(offset)
    return list(db.scalars(stmt).all())


def list_skills(
    db: Session,
    principal: Optional[Principal],
    name_prefix: Optional[str] = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> List[Skill]:
    """List skills from the shared taxonomy with optional prefix filter."""
    require_authenticated(principal)
    limit, offset = validate_pagination(limit, offset)
    stmt = select(Skill)
    if name_prefix:
        escaped = name_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        stmt = stmt.where(Skill.name.ilike(f"{escaped}%", escape="\\"))
    stmt = stmt.order_by(Skill.name).limit(limit).offset(offset)
    return list(db.scalars(stmt).all())


def get_role_skills(
    db: Session,
    onet_soc_code: str,
    principal: Optional[Principal],
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> List[RoleSkill]:
    """Retrieve required skills for a given O*NET role code."""
    require_authenticated(principal)
    limit, offset = validate_pagination(limit, offset)
    stmt = (
        select(RoleSkill)
        .options(joinedload(RoleSkill.skill))
        .where(RoleSkill.onet_soc_code == onet_soc_code)
        .order_by(desc(RoleSkill.relevance_score))
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())


def get_employee_skills(
    db: Session,
    employee_id: int,
    principal: Optional[Principal],
) -> List[EmployeeSkill]:
    """Retrieve skills possessed by an employee with SQL-level RBAC scope."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.EMPLOYEE_READ)
    require_employee_access(verified, employee_id)

    stmt = (
        select(EmployeeSkill)
        .options(joinedload(EmployeeSkill.skill))
        .where(EmployeeSkill.employee_id == employee_id)
    )
    scope = employee_scope_clause(EmployeeSkill.employee_id, verified)
    if scope is not None:
        stmt = stmt.where(scope)
    return list(db.scalars(stmt).all())


def get_employee_skill_gaps(
    db: Session,
    employee_id: int,
    principal: Optional[Principal],
) -> List[EmployeeSkillGap]:
    """Retrieve skill gaps for an employee with SQL-level RBAC scope."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.EMPLOYEE_READ)
    require_employee_access(verified, employee_id)

    stmt = (
        select(EmployeeSkillGap)
        .options(joinedload(EmployeeSkillGap.skill))
        .where(EmployeeSkillGap.employee_id == employee_id)
        .order_by(desc(EmployeeSkillGap.importance_score))
    )
    scope = employee_scope_clause(EmployeeSkillGap.employee_id, verified)
    if scope is not None:
        stmt = stmt.where(scope)
    return list(db.scalars(stmt).all())


def get_org_top_missing_skills(
    db: Session,
    principal: Optional[Principal],
    limit: int = 15,
) -> List[dict]:
    """Aggregate top org-wide missing skills (requires DASHBOARD_READ)."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.DASHBOARD_READ)
    limit, _ = validate_pagination(limit, 0)

    stmt = (
        select(
            Skill.name.label("skill"),
            func.count(EmployeeSkillGap.id).label("missing_count"),
            func.avg(EmployeeSkillGap.importance_score).label("avg_importance_score"),
        )
        .join(Skill, EmployeeSkillGap.skill_id == Skill.id)
        .group_by(Skill.name)
        .order_by(desc("missing_count"))
        .limit(limit)
    )
    rows = db.execute(stmt).all()
    return [
        {
            "skill": r.skill,
            "missing_count": int(r.missing_count),
            "avg_importance_score": float(r.avg_importance_score or 0.0),
        }
        for r in rows
    ]
