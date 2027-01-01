"""Thin Streamlit-compatible helpers for Phase 4D account management & self-service.

All business logic and authorization remain inside `app.services.account_service`.
This module owns only:
  - password confirmation checks before calling the service
  - short-lived `db_session()` scopes with commit on success / rollback on error
  - clearing the Streamlit session immediately after a password change
  - safe user-facing error translation (never exposing SQL, stack traces, or secrets)

One-time invitation and reset tokens are returned directly to the caller to render
once in the immediate submit response and are NEVER stored in `session_state`,
URL query params, files, or logs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, MutableMapping, Optional

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

from app.db.config import DatabaseConfigError
from app.db.session import db_session
from app.security.auth import (
    AuthenticationError,
    AuthorizationError,
    Principal,
)
from app.security.rbac import Permission, require_permission
from app.security.session import logout_session
from app.services import account_service

GENERIC_UI_ERROR = "Unable to complete the request. Please try again later."
DB_CONFIG_UI_ERROR = "Database service is not configured. Contact an administrator."


def _run_in_session(
    fn: Callable[[Session], Any],
    *,
    session_factory: Any = None,
    commit: bool = False,
) -> Any:
    """Execute a callable inside a short-lived `db_session()` scope."""
    with db_session(session_factory) as db:
        result = fn(db)
        if commit:
            db.commit()
        return result


def safe_error_message(exc: Exception) -> str:
    """Map exceptions to safe, non-leaking user-facing messages."""
    if isinstance(exc, DatabaseConfigError):
        return DB_CONFIG_UI_ERROR
    if isinstance(
        exc,
        (
            account_service.AccountError,
            AuthenticationError,
            AuthorizationError,
            ValueError,
        ),
    ):
        return str(exc)
    return GENERIC_UI_ERROR


def parse_optional_employee_id(raw: Optional[str]) -> Optional[int]:
    """Parse an optional Employee ID text input into a positive integer."""
    if raw is None or not str(raw).strip():
        return None
    text = str(raw).strip()
    if not text.isdigit() or int(text) <= 0:
        raise account_service.AccountValidationError(
            "Employee ID must be a positive integer."
        )
    return int(text)


def accept_invitation_ui(
    *,
    token: str,
    password: str,
    confirm_password: str,
    username: Optional[str] = None,
    session_factory: Any = None,
) -> Dict[str, Any]:
    """Validate password confirmation and redeem a single-use invitation token."""
    if not token or not token.strip():
        raise account_service.InvalidAccountTokenError("Invalid or expired invitation token.")
    if password != confirm_password:
        raise account_service.AccountValidationError("Passwords do not match.")

    clean_user = username.strip() if username and username.strip() else None
    return _run_in_session(
        lambda db: account_service.accept_invitation_db(
            db,
            token=token.strip(),
            password=password,
            username=clean_user,
        ),
        session_factory=session_factory,
        commit=True,
    )


def complete_password_reset_ui(
    *,
    token: str,
    new_password: str,
    confirm_password: str,
    session_factory: Any = None,
) -> Dict[str, Any]:
    """Validate password confirmation and complete a single-use password reset."""
    if not token or not token.strip():
        raise account_service.InvalidAccountTokenError("Invalid or expired reset token.")
    if new_password != confirm_password:
        raise account_service.AccountValidationError("Passwords do not match.")

    return _run_in_session(
        lambda db: account_service.complete_password_reset_db(
            db,
            token=token.strip(),
            new_password=new_password,
        ),
        session_factory=session_factory,
        commit=True,
    )


def change_password_ui(
    session_state: MutableMapping[str, Any],
    principal: Principal,
    *,
    current_password: str,
    new_password: str,
    confirm_password: str,
    session_factory: Any = None,
) -> Dict[str, Any]:
    """Change the signed-in user's password and immediately clear the session."""
    if new_password != confirm_password:
        raise account_service.AccountValidationError("Passwords do not match.")

    result = _run_in_session(
        lambda db: account_service.change_password_db(
            db,
            principal,
            current_password=current_password,
            new_password=new_password,
        ),
        session_factory=session_factory,
        commit=True,
    )
    logout_session(session_state)
    return result


def list_users_ui(
    principal: Principal,
    *,
    limit: int = 25,
    offset: int = 0,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
    session_factory: Any = None,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    return _run_in_session(
        lambda db: account_service.list_users_db(
            db,
            principal,
            limit=limit,
            offset=offset,
            role=role,
            is_active=is_active,
        ),
        session_factory=session_factory,
        commit=False,
    )


def invite_user_ui(
    principal: Principal,
    *,
    username: str,
    role: str,
    email: Optional[str] = None,
    employee_id: Optional[int] = None,
    department: Optional[str] = None,
    expires_in_hours: int = 72,
    session_factory: Any = None,
) -> Dict[str, Any]:
    """Invite an employee/manager and return the one-time token (never persisted in state)."""
    require_permission(principal, Permission.USERS_MANAGE)
    return _run_in_session(
        lambda db: account_service.invite_user_db(
            db,
            principal,
            username=username,
            role=role,
            email=email,
            employee_id=employee_id,
            department=department,
            expires_in_hours=expires_in_hours,
        ),
        session_factory=session_factory,
        commit=True,
    )


def update_user_ui(
    principal: Principal,
    user_id: int,
    *,
    email: Any = account_service._UNSET,
    employee_id: Any = account_service._UNSET,
    department: Any = account_service._UNSET,
    session_factory: Any = None,
) -> Dict[str, Any]:
    """Update permitted profile attributes (role is never editable here)."""
    require_permission(principal, Permission.USERS_MANAGE)
    return _run_in_session(
        lambda db: account_service.update_user_db(
            db,
            principal,
            user_id,
            email=email,
            employee_id=employee_id,
            department=department,
        ),
        session_factory=session_factory,
        commit=True,
    )


def set_user_active_ui(
    principal: Principal,
    user_id: int,
    *,
    is_active: bool,
    session_factory: Any = None,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    return _run_in_session(
        lambda db: account_service.set_user_active_db(
            db,
            principal,
            user_id,
            is_active=is_active,
        ),
        session_factory=session_factory,
        commit=True,
    )


def assign_manager_employee_ui(
    principal: Principal,
    *,
    manager_user_id: int,
    employee_id: int,
    session_factory: Any = None,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    return _run_in_session(
        lambda db: account_service.assign_manager_employee_db(
            db,
            principal,
            manager_user_id=manager_user_id,
            employee_id=employee_id,
        ),
        session_factory=session_factory,
        commit=True,
    )


def remove_manager_employee_ui(
    principal: Principal,
    *,
    manager_user_id: int,
    employee_id: int,
    session_factory: Any = None,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    return _run_in_session(
        lambda db: account_service.remove_manager_employee_db(
            db,
            principal,
            manager_user_id=manager_user_id,
            employee_id=employee_id,
        ),
        session_factory=session_factory,
        commit=True,
    )


def request_password_reset_ui(
    principal: Principal,
    user_id: int,
    *,
    expires_in_hours: int = 1,
    session_factory: Any = None,
) -> Dict[str, Any]:
    """Issue a one-time reset token (never persisted in state)."""
    require_permission(principal, Permission.USERS_MANAGE)
    return _run_in_session(
        lambda db: account_service.request_password_reset_db(
            db,
            principal,
            user_id,
            expires_in_hours=expires_in_hours,
        ),
        session_factory=session_factory,
        commit=True,
    )
