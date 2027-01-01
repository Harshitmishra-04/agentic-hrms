"""Isolated survey-cohort repository (NO join to employees, hr_admin only)."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import SurveyEngagementRecord, SurveyPerformanceRecord
from app.repositories._common import (
    DEFAULT_LIMIT,
    require_hr_admin,
    validate_pagination,
)
from app.security.auth import Principal


def get_engagement_summary(
    db: Session,
    principal: Optional[Principal],
) -> dict:
    """Return aggregate stats for the isolated survey cohort (hr_admin only)."""
    require_hr_admin(principal)
    avg_eng, avg_sat, avg_wlb, count = db.execute(
        select(
            func.avg(SurveyEngagementRecord.engagement_score),
            func.avg(SurveyEngagementRecord.satisfaction_score),
            func.avg(SurveyEngagementRecord.work_life_balance_score),
            func.count(SurveyEngagementRecord.survey_employee_id),
        )
    ).one()

    return {
        "total_records": int(count or 0),
        "avg_engagement_score": float(avg_eng) if avg_eng is not None else None,
        "avg_satisfaction_score": float(avg_sat) if avg_sat is not None else None,
        "avg_work_life_balance_score": float(avg_wlb) if avg_wlb is not None else None,
    }


def list_engagement_records(
    db: Session,
    principal: Optional[Principal],
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> List[SurveyEngagementRecord]:
    """List isolated survey engagement records (hr_admin only)."""
    require_hr_admin(principal)
    limit, offset = validate_pagination(limit, offset)
    stmt = (
        select(SurveyEngagementRecord)
        .order_by(SurveyEngagementRecord.survey_employee_id)
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())


def list_performance_records(
    db: Session,
    principal: Optional[Principal],
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> List[SurveyPerformanceRecord]:
    """List isolated survey performance/training records (hr_admin only)."""
    require_hr_admin(principal)
    limit, offset = validate_pagination(limit, offset)
    stmt = (
        select(SurveyPerformanceRecord)
        .order_by(SurveyPerformanceRecord.survey_employee_id)
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())
