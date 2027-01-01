"""RBAC-scoped employee and attrition-score repository."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.db.models import Department, Employee, EmployeeAttritionScore
from app.repositories._common import (
    DEFAULT_LIMIT,
    employee_scope_clause,
    require_authenticated,
    validate_pagination,
    validate_sort_field,
)
from app.security.auth import Principal
from app.security.rbac import (
    Permission,
    require_employee_access,
    require_permission,
)

_EMPLOYEE_SORT_COLUMNS = {
    "employee_id": Employee.employee_id,
    "job_role": Employee.job_role,
    "age": Employee.age,
    "monthly_income": Employee.monthly_income,
    "years_at_company": Employee.years_at_company,
}


def get_employee_by_id(
    db: Session,
    employee_id: int,
    principal: Optional[Principal],
) -> Optional[Employee]:
    """Retrieve a single employee record enforcing RBAC at both guard and SQL level."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.EMPLOYEE_READ)
    require_employee_access(verified, employee_id)

    stmt = (
        select(Employee)
        .options(joinedload(Employee.department))
        .where(Employee.employee_id == employee_id)
    )
    scope = employee_scope_clause(Employee.employee_id, verified)
    if scope is not None:
        stmt = stmt.where(scope)
    return db.scalars(stmt).first()


def list_employees(
    db: Session,
    principal: Optional[Principal],
    department_name: Optional[str] = None,
    job_role: Optional[str] = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    sort_by: str = "employee_id",
    sort_dir: str = "asc",
) -> List[Employee]:
    """List employees strictly filtered in SQL by the authenticated principal's scope."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.EMPLOYEE_READ)
    limit, offset = validate_pagination(limit, offset)
    sort_key = validate_sort_field(sort_by, tuple(_EMPLOYEE_SORT_COLUMNS.keys()))
    if sort_dir not in {"asc", "desc"}:
        raise ValueError("sort_dir must be 'asc' or 'desc'.")

    stmt = select(Employee).options(joinedload(Employee.department))
    scope = employee_scope_clause(Employee.employee_id, verified)
    if scope is not None:
        stmt = stmt.where(scope)

    if department_name:
        stmt = stmt.join(Department, Employee.department_id == Department.id).where(
            Department.name == department_name
        )
    if job_role:
        stmt = stmt.where(Employee.job_role == job_role)

    order_col = _EMPLOYEE_SORT_COLUMNS[sort_key]
    stmt = stmt.order_by(asc(order_col) if sort_dir == "asc" else desc(order_col))
    stmt = stmt.limit(limit).offset(offset)
    return list(db.scalars(stmt).all())


def get_employee_attrition_score(
    db: Session,
    employee_id: int,
    principal: Optional[Principal],
) -> Optional[EmployeeAttritionScore]:
    """Retrieve attrition score for one employee (restricted to hr_admin per Phase 2)."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.ATTRITION_PREDICT)
    require_employee_access(verified, employee_id)

    stmt = select(EmployeeAttritionScore).where(
        EmployeeAttritionScore.employee_id == employee_id
    )
    scope = employee_scope_clause(EmployeeAttritionScore.employee_id, verified)
    if scope is not None:
        stmt = stmt.where(scope)
    return db.scalars(stmt).first()


def get_attrition_summary(
    db: Session,
    principal: Optional[Principal],
) -> dict:
    """Return org-wide attrition summary (restricted to hr_admin per Phase 2)."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.ATTRITION_PREDICT)

    avg_prob, total = db.execute(
        select(
            func.avg(EmployeeAttritionScore.attrition_probability),
            func.count(EmployeeAttritionScore.employee_id),
        )
    ).one()

    bucket_rows = db.execute(
        select(
            EmployeeAttritionScore.risk_bucket,
            func.count(EmployeeAttritionScore.employee_id),
        ).group_by(EmployeeAttritionScore.risk_bucket)
    ).all()

    return {
        "total_employees": int(total or 0),
        "average_probability": float(avg_prob or 0.0),
        "risk_counts": {bucket: int(count) for bucket, count in bucket_rows},
    }
