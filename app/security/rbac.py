"""Centralized server-side Role-Based Access Control (RBAC)."""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional

from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.db.config import DatabaseConfigError
from app.db.session import get_db
from app.security.auth import (
    AuthConfigError,
    AuthenticationError,
    AuthorizationError,
    Principal,
    VALID_ROLES,
    verify_access_token_db,
)


class Permission:
    DASHBOARD_READ = "dashboard:read"
    ATTRITION_PREDICT = "attrition:predict"
    EMPLOYEE_READ = "employee:read"
    RAG_ASK = "rag:ask"
    AGENT_WORKFORCE_CHECK = "agent:workforce_check"
    CAREER_SIMULATE = "career:simulate"
    USERS_MANAGE = "users:manage"


ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    "hr_admin": frozenset(
        {
            Permission.DASHBOARD_READ,
            Permission.ATTRITION_PREDICT,
            Permission.EMPLOYEE_READ,
            Permission.RAG_ASK,
            Permission.AGENT_WORKFORCE_CHECK,
            Permission.CAREER_SIMULATE,
            Permission.USERS_MANAGE,
        }
    ),
    "manager": frozenset(
        {
            Permission.DASHBOARD_READ,
            Permission.EMPLOYEE_READ,
            Permission.RAG_ASK,
            Permission.AGENT_WORKFORCE_CHECK,
            Permission.CAREER_SIMULATE,
        }
    ),
    "employee": frozenset(
        {
            Permission.EMPLOYEE_READ,
            Permission.RAG_ASK,
            Permission.AGENT_WORKFORCE_CHECK,
            Permission.CAREER_SIMULATE,
        }
    ),
}

# Single source of truth for agent tool authorization (reused by ToolAuthorizer)
TOOL_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    "get_employee_profile": frozenset({"hr_admin", "manager", "employee"}),
    "get_skills": frozenset({"hr_admin", "manager", "employee"}),
    "get_role_requirements": frozenset({"hr_admin", "manager"}),
    "calculate_skill_gap": frozenset({"hr_admin", "manager"}),
    "recommend_courses": frozenset({"hr_admin", "manager", "employee"}),
    "generate_learning_plan": frozenset({"hr_admin", "manager"}),
}


def has_permission(principal: Optional[Principal], permission: str) -> bool:
    if principal is None or principal.role not in ROLE_PERMISSIONS:
        return False
    return permission in ROLE_PERMISSIONS[principal.role]


def require_permission(principal: Optional[Principal], permission: str) -> None:
    if principal is None:
        raise AuthenticationError("Authentication required.")
    if not has_permission(principal, permission):
        raise AuthorizationError("You do not have permission to perform this action.")


def can_access_employee(principal: Optional[Principal], employee_id: int) -> bool:
    if principal is None or not isinstance(employee_id, int) or isinstance(employee_id, bool) or employee_id <= 0:
        return False
    if principal.role == "hr_admin":
        return True
    if principal.role == "manager":
        return employee_id in principal.managed_employee_ids or (
            principal.employee_id is not None and employee_id == principal.employee_id
        )
    if principal.role == "employee":
        return principal.employee_id is not None and employee_id == principal.employee_id
    return False


def require_employee_access(principal: Optional[Principal], employee_id: int) -> None:
    if principal is None:
        raise AuthenticationError("Authentication required.")
    if not can_access_employee(principal, employee_id):
        raise AuthorizationError("You are not authorized to access this employee record.")


def can_use_tool(principal: Optional[Principal], tool_name: str) -> bool:
    if principal is None:
        return False
    allowed_roles = TOOL_PERMISSIONS.get(tool_name)
    if not allowed_roles:
        return False
    return principal.role in allowed_roles


def get_current_principal(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> Principal:
    """FastAPI dependency that verifies a Bearer token against current DB state."""
    if not authorization or not isinstance(authorization, str):
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=401,
            detail="Invalid authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return verify_access_token_db(db, parts[1].strip())
    except AuthConfigError:
        raise HTTPException(
            status_code=500,
            detail="Authentication service is not configured.",
        )
    except DatabaseConfigError:
        raise HTTPException(
            status_code=503,
            detail="Database service is not configured.",
        )
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )
