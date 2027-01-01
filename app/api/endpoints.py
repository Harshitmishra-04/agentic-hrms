from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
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
from app.services import attrition_service, engagement_service, recommendation_service, skill_gap_service, rag_service, agentic_service
from app.utils.logging_config import get_logger
from app.validation.schemas import (
    AttritionPredictRequest,
    DashboardQuery,
    EmployeeLookupRequest,
    SkillGapsQuery,
    RAGQueryRequest,
    AgentWorkflowRequest,
    LoginRequest,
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
