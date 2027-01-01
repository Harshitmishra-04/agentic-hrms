"""RBAC-scoped course catalog and employee recommendation repository."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session, joinedload

from app.db.models import Course, CourseRecommendation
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

_COURSE_SORT_COLUMNS = {
    "course_title": Course.course_title,
    "target_skill": Course.target_skill,
    "difficulty": Course.difficulty,
    "duration_days": Course.duration_days,
}


def list_courses(
    db: Session,
    principal: Optional[Principal],
    difficulty: Optional[str] = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    sort_by: str = "course_title",
    sort_dir: str = "asc",
) -> List[Course]:
    """List training catalog courses with safe filtering and pagination."""
    require_authenticated(principal)
    limit, offset = validate_pagination(limit, offset)
    sort_key = validate_sort_field(sort_by, tuple(_COURSE_SORT_COLUMNS.keys()))
    if sort_dir not in {"asc", "desc"}:
        raise ValueError("sort_dir must be 'asc' or 'desc'.")

    stmt = select(Course)
    if difficulty:
        stmt = stmt.where(Course.difficulty == difficulty)

    col = _COURSE_SORT_COLUMNS[sort_key]
    stmt = stmt.order_by(asc(col) if sort_dir == "asc" else desc(col))
    stmt = stmt.limit(limit).offset(offset)
    return list(db.scalars(stmt).all())


def get_employee_recommendations(
    db: Session,
    employee_id: int,
    principal: Optional[Principal],
) -> List[CourseRecommendation]:
    """Retrieve ranked course recommendations for one employee with SQL-level RBAC."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.EMPLOYEE_READ)
    require_employee_access(verified, employee_id)

    stmt = (
        select(CourseRecommendation)
        .options(joinedload(CourseRecommendation.course))
        .where(CourseRecommendation.employee_id == employee_id)
        .order_by(asc(CourseRecommendation.rank))
    )
    scope = employee_scope_clause(CourseRecommendation.employee_id, verified)
    if scope is not None:
        stmt = stmt.where(scope)
    return list(db.scalars(stmt).all())
