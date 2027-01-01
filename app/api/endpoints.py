from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy.orm import Session

from app.db.config import DatabaseConfigError
from app.db.session import get_db
from app.security.auth import (
    AuthConfigError,
    AuthenticationError,
    AuthorizationError,
    Principal,
    RateLimitError,
    authenticate_user_db,
    create_access_token,
    get_token_ttl_seconds,
)
from app.security.rbac import (
    Permission,
    get_current_principal,
    require_employee_access,
    require_permission,
)
from app.services import (
    account_service,
    agentic_service,
    attrition_service,
    engagement_service,
    rag_service,
    recommendation_service,
    skill_gap_service,
)
from app.utils.logging_config import get_logger
from app.validation.schemas import (
    AcceptInvitationRequest,
    AgentWorkflowRequest,
    AttritionPredictRequest,
    DashboardQuery,
    EmployeeLookupRequest,
    LoginRequest,
    ManagerAssignmentRequest,
    PasswordChangeRequest,
    PasswordResetCompleteRequest,
    PasswordResetRequest,
    RAGQueryRequest,
    SkillGapsQuery,
    UserInviteRequest,
    UserUpdateRequest,
)

router = APIRouter()


@router.post("/auth/login")
def login(
    credentials: LoginRequest,
    db: Annotated[Session, Depends(get_db)],
):
    """Verify user credentials against the database and issue a signed bearer token."""
    logger = get_logger()
    try:
        principal = authenticate_user_db(db, credentials.username, credentials.password)
        token = create_access_token(principal)
        expires_in = get_token_ttl_seconds()
        db.commit()
        logger.info("User authenticated successfully (role=%s)", principal.role)
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": expires_in,
            "user": principal.to_public_dict(),
        }
    except RateLimitError as exc:
        logger.warning("Login rate limited")
        raise HTTPException(status_code=429, detail=str(exc))
    except AuthenticationError as exc:
        logger.warning("Authentication failed")
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )
    except AuthConfigError:
        logger.exception("Authentication configuration error")
        raise HTTPException(status_code=500, detail="Authentication service is not configured.")


@router.get("/auth/me")
def get_me(principal: Annotated[Principal, Depends(get_current_principal)]):
    """Return the authenticated principal derived from the verified bearer token."""
    return principal.to_public_dict()


@router.post("/auth/logout")
def logout(principal: Annotated[Principal, Depends(get_current_principal)]):
    """Acknowledge logout (client must discard the stateless bearer token)."""
    logger = get_logger()
    logger.info("User logged out (role=%s)", principal.role)
    return {"status": "logged_out"}


@router.post("/predict/attrition")
def predict_attrition(
    employee_data: AttritionPredictRequest,
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Predicts attrition probability and risk bucket for a raw employee record.
    Restricted to hr_admin. Invalid payloads return 400 before the model is invoked.
    """
    try:
        require_permission(principal, Permission.ATTRITION_PREDICT)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    logger = get_logger()
    logger.info(
        "Attrition prediction requested (role=%s, employee_id=%s)",
        principal.role,
        employee_data.EmployeeNumber,
    )
    try:
        result = attrition_service.predict_single_employee_db(
            db,
            principal,
            employee_data.model_dump(by_alias=True, exclude_none=True),
        )
        return result
    except DatabaseConfigError:
        logger.exception("Database configuration error")
        raise HTTPException(status_code=503, detail="Database service is not configured.")
    except Exception:
        logger.exception("Attrition prediction failed")
        raise HTTPException(status_code=500, detail="Internal server error.")


@router.get("/dashboard/summary")
def get_dashboard_summary(
    _query: Annotated[DashboardQuery, Depends()],
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Retrieves high-level summary statistics across attrition, engagement, and skill gaps.
    Attrition and isolated survey engagement sections are restricted to hr_admin.
    """
    try:
        require_permission(principal, Permission.DASHBOARD_READ)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    try:
        attr_summary = attrition_service.get_overall_attrition_summary_db(db, principal)
    except AuthorizationError:
        attr_summary = {}

    try:
        eng_summary = engagement_service.get_overall_engagement_summary_db(db, principal)
    except AuthorizationError:
        eng_summary = {}

    skills_summary = skill_gap_service.get_org_skill_gaps_summary_db(db, principal)
    avg_skill_gap_count = skill_gap_service.get_org_avg_skill_gap_count_db(db, principal)
    recs_summary = recommendation_service.get_recommendations_summary_db(db, principal)

    return {
        "attrition": attr_summary,
        "engagement": eng_summary,
        "skills": {**skills_summary, "avg_skill_gap_count": avg_skill_gap_count},
        "recommendations": recs_summary,
    }


@router.get("/dashboard/attrition-by-department")
def get_department_attrition(
    _query: Annotated[DashboardQuery, Depends()],
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Retrieves department-level attrition statistics and risk distributions (hr_admin only).
    """
    try:
        require_permission(principal, Permission.DASHBOARD_READ)
        return attrition_service.get_attrition_by_department_db(db, principal)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


@router.get("/dashboard/skill-gaps")
def get_skill_gaps(
    query: Annotated[SkillGapsQuery, Depends()],
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Retrieves organization-wide skill gap summary and the top missing skills.
    """
    try:
        require_permission(principal, Permission.DASHBOARD_READ)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    summary = skill_gap_service.get_org_skill_gaps_summary_db(db, principal)
    top_skills = skill_gap_service.get_top_missing_skills_db(db, principal, limit=query.limit)
    return {
        "summary": summary,
        "top_missing_skills": top_skills,
    }


@router.get("/dashboard/recommendations")
def get_recommendations(
    _query: Annotated[DashboardQuery, Depends()],
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Retrieves the course catalog and distribution counts for recommended courses.
    """
    try:
        require_permission(principal, Permission.DASHBOARD_READ)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    catalog = recommendation_service.get_course_catalog_db(db, principal)
    summary = recommendation_service.get_recommendations_summary_db(db, principal)
    return {
        "catalog": catalog,
        "summary": summary,
    }


@router.get("/employees/{employee_id}")
def get_employee_record(
    employee_id: Annotated[int, Path(gt=0)],
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Retrieves the master analytical record for a specific employee ID,
    enforcing server-side role and record-level scope checks.
    """
    try:
        require_permission(principal, Permission.EMPLOYEE_READ)
        require_employee_access(principal, employee_id)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    params = EmployeeLookupRequest(employee_id=employee_id)
    record = attrition_service.get_employee_intelligence_db(db, params.employee_id, principal)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Employee ID {employee_id} not found.")
    return record


@router.post("/rag/ask")
def ask_rag_question(
    request: RAGQueryRequest,
    principal: Annotated[Principal, Depends(get_current_principal)],
):
    """
    Answers HR policy questions using hybrid retrieval (BM25 + vector) + reranking.
    """
    try:
        require_permission(principal, Permission.RAG_ASK)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    logger = get_logger()
    logger.info("RAG query received (role=%s, length=%d)", principal.role, len(request.query))

    try:
        result = rag_service.ask_question(request.query, top_k=request.top_k)
        return result
    except Exception:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=500, detail="Internal server error.")


@router.post("/agent/workforce-check")
def run_workforce_check(
    request: AgentWorkflowRequest,
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """
    Runs a 5-step tool sequence for workforce intelligence backed by SQLAlchemy repositories.

    The caller's role is ALWAYS derived from the verified authentication token
    (any client-supplied user_role field is ignored).
    """
    try:
        require_permission(principal, Permission.AGENT_WORKFORCE_CHECK)
        require_employee_access(principal, request.employee_id)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    logger = get_logger()
    try:
        return agentic_service.run_workforce_check_db(
            request.employee_id,
            principal=principal,
            db=db,
        )
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except Exception:
        logger.exception("Workforce check failed")
        raise HTTPException(status_code=500, detail="Internal server error.")


# ---------------------------------------------------------------------------
# Phase 4C: Account management, invitations, password change & reset APIs
# ---------------------------------------------------------------------------


def _raise_account_http_error(exc: Exception) -> None:
    if isinstance(exc, AuthorizationError):
        raise HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, AuthenticationError):
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )
    if isinstance(exc, account_service.AccountNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, account_service.AccountConflictError):
        raise HTTPException(status_code=409, detail=str(exc))
    if isinstance(
        exc,
        (
            account_service.AccountValidationError,
            account_service.InvalidAccountTokenError,
            ValueError,
        ),
    ):
        raise HTTPException(status_code=400, detail=str(exc))
    raise exc


@router.get("/admin/users")
def admin_list_users(
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    role: Optional[str] = Query(default=None),
    is_active: Optional[bool] = Query(default=None),
):
    """List user accounts with safe pagination (hr_admin only)."""
    try:
        return account_service.list_users_db(
            db,
            principal,
            limit=limit,
            offset=offset,
            role=role,
            is_active=is_active,
        )
    except Exception as exc:
        _raise_account_http_error(exc)


@router.get("/admin/users/{user_id}")
def admin_get_user(
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    user_id: int = Path(..., gt=0),
):
    """Retrieve a single user's safe account details (hr_admin only)."""
    try:
        return account_service.get_user_detail_db(db, principal, user_id)
    except Exception as exc:
        _raise_account_http_error(exc)


@router.post("/admin/users/invite", status_code=201)
def admin_invite_user(
    payload: UserInviteRequest,
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """Create an inactive employee/manager account and return its single-use invite token once."""
    logger = get_logger()
    try:
        result = account_service.invite_user_db(
            db,
            principal,
            username=payload.username,
            role=payload.role,
            email=payload.email,
            employee_id=payload.employee_id,
            department=payload.department,
            expires_in_hours=payload.expires_in_hours,
        )
        db.commit()
        logger.info("User invitation created (role=%s)", payload.role)
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.patch("/admin/users/{user_id}")
def admin_update_user(
    payload: UserUpdateRequest,
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    user_id: int = Path(..., gt=0),
):
    """Update permitted attributes on a user account (hr_admin only; role immutable)."""
    fields = payload.model_fields_set
    try:
        result = account_service.update_user_db(
            db,
            principal,
            user_id,
            email=payload.email if "email" in fields else account_service._UNSET,
            employee_id=(
                payload.employee_id if "employee_id" in fields else account_service._UNSET
            ),
            department=(
                payload.department if "department" in fields else account_service._UNSET
            ),
            is_active=payload.is_active if "is_active" in fields else account_service._UNSET,
        )
        db.commit()
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.post("/admin/users/{user_id}/activate")
def admin_activate_user(
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    user_id: int = Path(..., gt=0),
):
    """Activate a user account (hr_admin only)."""
    try:
        result = account_service.set_user_active_db(db, principal, user_id, is_active=True)
        db.commit()
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.post("/admin/users/{user_id}/deactivate")
def admin_deactivate_user(
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    user_id: int = Path(..., gt=0),
):
    """Deactivate a user account and revoke existing tokens (hr_admin only)."""
    try:
        result = account_service.set_user_active_db(db, principal, user_id, is_active=False)
        db.commit()
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.post("/admin/users/{user_id}/assignments", status_code=201)
def admin_assign_manager_employee(
    payload: ManagerAssignmentRequest,
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    user_id: int = Path(..., gt=0),
):
    """Assign an employee to a manager's visibility scope (hr_admin only)."""
    try:
        result = account_service.assign_manager_employee_db(
            db,
            principal,
            manager_user_id=user_id,
            employee_id=payload.employee_id,
        )
        db.commit()
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.delete("/admin/users/{user_id}/assignments/{employee_id}")
def admin_remove_manager_employee(
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    user_id: int = Path(..., gt=0),
    employee_id: int = Path(..., gt=0),
):
    """Remove an employee from a manager's visibility scope (hr_admin only)."""
    try:
        result = account_service.remove_manager_employee_db(
            db,
            principal,
            manager_user_id=user_id,
            employee_id=employee_id,
        )
        db.commit()
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.post("/admin/users/{user_id}/password-reset", status_code=201)
def admin_request_password_reset(
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
    user_id: int = Path(..., gt=0),
    payload: Optional[PasswordResetRequest] = None,
):
    """Issue a single-use password reset token returned once to the HR Admin."""
    logger = get_logger()
    ttl_hours = payload.expires_in_hours if payload is not None else 1
    try:
        result = account_service.request_password_reset_db(
            db,
            principal,
            user_id,
            expires_in_hours=ttl_hours,
        )
        db.commit()
        logger.info("Password reset token issued for user_id=%d", user_id)
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.post("/auth/invitations/accept")
def accept_invitation(
    payload: AcceptInvitationRequest,
    db: Annotated[Session, Depends(get_db)],
):
    """Redeem a single-use invitation token, set password, and activate the account."""
    logger = get_logger()
    try:
        result = account_service.accept_invitation_db(
            db,
            token=payload.token,
            password=payload.password,
            username=payload.username,
        )
        db.commit()
        logger.info("Invitation accepted (role=%s)", result["role"])
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.post("/auth/password/change")
def change_password(
    payload: PasswordChangeRequest,
    principal: Annotated[Principal, Depends(get_current_principal)],
    db: Annotated[Session, Depends(get_db)],
):
    """Change the authenticated user's password and invalidate existing tokens."""
    logger = get_logger()
    try:
        result = account_service.change_password_db(
            db,
            principal,
            current_password=payload.current_password,
            new_password=payload.new_password,
        )
        db.commit()
        logger.info("Password changed (role=%s)", principal.role)
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)


@router.post("/auth/password/reset/complete")
def complete_password_reset(
    payload: PasswordResetCompleteRequest,
    db: Annotated[Session, Depends(get_db)],
):
    """Complete a password reset using a valid single-use reset token."""
    logger = get_logger()
    try:
        result = account_service.complete_password_reset_db(
            db,
            token=payload.token,
            new_password=payload.new_password,
        )
        db.commit()
        logger.info("Password reset completed")
        return result
    except Exception as exc:
        db.rollback()
        _raise_account_http_error(exc)
