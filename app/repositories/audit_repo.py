"""Append-only prediction audit log repository with RBAC scope enforcement."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import PredictionLog
from app.repositories._common import (
    DEFAULT_LIMIT,
    employee_scope_clause,
    require_authenticated,
    require_hr_admin,
    validate_pagination,
)
from app.security.auth import Principal
from app.security.rbac import (
    Permission,
    require_employee_access,
    require_permission,
)


def record_prediction(
    db: Session,
    principal: Optional[Principal],
    model_version: str,
    probability: float,
    risk_level: str,
    employee_id: Optional[int] = None,
) -> PredictionLog:
    """Append a single prediction log entry (requires ATTRITION_PREDICT)."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.ATTRITION_PREDICT)

    entry = PredictionLog(
        timestamp=datetime.now(timezone.utc),
        employee_id=employee_id,
        model_version=model_version,
        probability=float(probability),
        risk_level=risk_level,
        requested_by_user=verified.username,
    )
    db.add(entry)
    db.flush()
    return entry


def get_prediction_logs_for_employee(
    db: Session,
    employee_id: int,
    principal: Optional[Principal],
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> List[PredictionLog]:
    """Retrieve prediction history for one employee with SQL-level RBAC scope."""
    verified = require_authenticated(principal)
    require_permission(verified, Permission.EMPLOYEE_READ)
    require_employee_access(verified, employee_id)
    limit, offset = validate_pagination(limit, offset)

    stmt = (
        select(PredictionLog)
        .where(PredictionLog.employee_id == employee_id)
        .order_by(desc(PredictionLog.timestamp))
        .limit(limit)
        .offset(offset)
    )
    scope = employee_scope_clause(PredictionLog.employee_id, verified)
    if scope is not None:
        stmt = stmt.where(scope)
    return list(db.scalars(stmt).all())


def list_all_prediction_logs(
    db: Session,
    principal: Optional[Principal],
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> List[PredictionLog]:
    """List organization-wide prediction logs (restricted to hr_admin)."""
    require_hr_admin(principal)
    limit, offset = validate_pagination(limit, offset)
    stmt = (
        select(PredictionLog)
        .order_by(desc(PredictionLog.timestamp))
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())
