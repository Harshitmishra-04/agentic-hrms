"""Account management, invitations, password change, and password reset service.

Security guarantees:
  - Only `hr_admin` (`Permission.USERS_MANAGE`) can manage users or assignments.
  - Ordinary invitations only allow `employee` or `manager` roles (no hr_admin creation).
  - Raw invitation/reset tokens are generated with `secrets.token_urlsafe(32)`,
    returned once to the authorized HR Admin, and NEVER stored or logged.
  - Only SHA-256 hashes of tokens are stored in `account_tokens`.
  - Token redemption uses an atomic conditional UPDATE to prevent replay and
    concurrent double redemption.
  - Password changes, resets, and deactivations increment `token_version` to
    invalidate existing JWT access tokens immediately.
  - Responses never include `password_hash`, `token_hash`, or raw tokens on reads.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import User
from app.repositories import user_repo
from app.security.auth import (
    AuthenticationError,
    Principal,
    hash_password,
    validate_password_strength,
    verify_password,
)
from app.security.rbac import Permission, require_permission

INVITE_ROLES = frozenset({"employee", "manager"})
DEFAULT_INVITE_TTL_HOURS = 72
DEFAULT_RESET_TTL_HOURS = 1
_UNSET = object()


class AccountError(Exception):
    """Base exception for account-management operations."""


class AccountNotFoundError(AccountError):
    """Raised when a target user or assignment does not exist (HTTP 404)."""


class AccountConflictError(AccountError):
    """Raised on duplicate username/email/employee mapping or assignment (HTTP 409)."""


class AccountValidationError(AccountError):
    """Raised on invalid account input or disallowed operation (HTTP 400)."""


class InvalidAccountTokenError(AccountError):
    """Raised when an invitation or reset token is invalid, expired, or used (HTTP 400)."""


def generate_secure_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _normalize_username(username: str) -> str:
    clean = (username or "").strip()
    if not clean or any(ch.isspace() for ch in clean) or len(clean) > 128:
        raise AccountValidationError(
            "Username must be 1-128 characters and contain no whitespace."
        )
    return clean


def _normalize_email(email: Optional[str]) -> Optional[str]:
    if email is None:
        return None
    clean = email.strip().lower()
    if not clean:
        return None
    if "@" not in clean or "." not in clean.split("@", 1)[-1] or len(clean) > 255:
        raise AccountValidationError("Invalid email address.")
    return clean


def _normalize_department(department: Optional[str]) -> Optional[str]:
    if department is None:
        return None
    clean = department.strip()
    if not clean:
        return None
    if len(clean) > 128:
        raise AccountValidationError("Department must be 128 characters or fewer.")
    return clean


def serialize_user(
    user: User,
    managed_employee_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Return safe public/admin account representation (never exposes hashes/tokens)."""
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "role": user.role,
        "employee_id": user.employee_id,
        "department": user.department,
        "is_active": bool(user.is_active),
        "must_change_password": bool(user.must_change_password),
        "managed_employee_ids": (
            sorted(managed_employee_ids) if managed_employee_ids is not None else []
        ),
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "updated_at": user.updated_at.isoformat() if user.updated_at else None,
        "last_login_at": user.last_login_at.isoformat() if user.last_login_at else None,
    }


def list_users_db(
    db: Session,
    principal: Principal,
    *,
    limit: int = 50,
    offset: int = 0,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    users, total = user_repo.list_users(
        db, principal, limit=limit, offset=offset, role=role, is_active=is_active
    )
    items = []
    for user in users:
        managed = (
            user_repo.list_manager_assignments(db, user.id)
            if user.role == "manager"
            else []
        )
        items.append(serialize_user(user, managed))
    return {"items": items, "total": total, "limit": limit, "offset": offset}


def get_user_detail_db(
    db: Session,
    principal: Principal,
    user_id: int,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    user = user_repo.get_user_by_id(db, user_id, principal)
    if user is None:
        raise AccountNotFoundError("User account not found.")
    managed = (
        user_repo.list_manager_assignments(db, user.id)
        if user.role == "manager"
        else []
    )
    return serialize_user(user, managed)


def invite_user_db(
    db: Session,
    principal: Principal,
    *,
    username: str,
    role: str,
    email: Optional[str] = None,
    employee_id: Optional[int] = None,
    department: Optional[str] = None,
    expires_in_hours: int = DEFAULT_INVITE_TTL_HOURS,
) -> Dict[str, Any]:
    """Create an inactive employee/manager user and a single-use invite token."""
    require_permission(principal, Permission.USERS_MANAGE)

    if role not in INVITE_ROLES:
        raise AccountValidationError(
            "Only 'employee' or 'manager' accounts may be created via invitation."
        )
    if expires_in_hours < 1 or expires_in_hours > 24 * 14:
        raise AccountValidationError("expires_in_hours must be between 1 and 336.")

    clean_username = _normalize_username(username)
    clean_email = _normalize_email(email)
    clean_dept = _normalize_department(department)

    if user_repo.get_user_by_username(db, clean_username) is not None:
        raise AccountConflictError("Username is already in use.")
    if clean_email is not None and user_repo.get_user_by_email(db, clean_email) is not None:
        raise AccountConflictError("Email address is already in use.")

    if employee_id is not None:
        if not isinstance(employee_id, int) or isinstance(employee_id, bool) or employee_id <= 0:
            raise AccountValidationError("employee_id must be a positive integer.")
        if not user_repo.employee_exists(db, employee_id):
            raise AccountValidationError("Referenced employee does not exist.")
        if user_repo.get_user_by_employee_id(db, employee_id) is not None:
            raise AccountConflictError("Employee is already linked to another user account.")

    # Unguessable placeholder hash; account remains inactive until invite acceptance.
    placeholder_hash = hash_password(secrets.token_urlsafe(32))
    user = User(
        username=clean_username,
        email=clean_email,
        password_hash=placeholder_hash,
        role=role,
        employee_id=employee_id,
        department=clean_dept,
        is_active=False,
        must_change_password=False,
        token_version=0,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError as exc:
        raise AccountConflictError("Account conflicts with an existing record.") from exc

    raw_token = generate_secure_token()
    expires_at = datetime.now(timezone.utc) + timedelta(hours=expires_in_hours)
    user_repo.create_account_token(
        db,
        user_id=user.id,
        token_hash=hash_token(raw_token),
        purpose="invite",
        expires_at=expires_at,
    )
    return {
        "user": serialize_user(user, []),
        "invite_token": raw_token,
        "expires_at": expires_at.isoformat(),
    }


def accept_invitation_db(
    db: Session,
    *,
    token: str,
    password: str,
    username: Optional[str] = None,
) -> Dict[str, Any]:
    """Redeem a single-use invite token, set password, and activate the account."""
    if not token or not isinstance(token, str) or not token.strip():
        raise InvalidAccountTokenError("Invalid or expired invitation token.")
    try:
        validate_password_strength(password)
    except ValueError as exc:
        raise AccountValidationError(str(exc)) from exc

    token_hash = hash_token(token.strip())

    # Validate optional username match BEFORE consuming the token so a mismatch
    # never marks the invitation used even for direct callers that do not roll back.
    if username is not None and username.strip():
        candidate = user_repo.get_valid_account_token(
            db,
            token_hash=token_hash,
            purpose="invite",
        )
        if candidate is None:
            raise InvalidAccountTokenError("Invalid or expired invitation token.")
        candidate_user = db.get(User, candidate.user_id)
        if candidate_user is None or username.strip() != candidate_user.username:
            raise InvalidAccountTokenError("Invalid or expired invitation token.")

    claimed = user_repo.consume_account_token_atomic(
        db,
        token_hash=token_hash,
        purpose="invite",
    )
    if claimed is None:
        raise InvalidAccountTokenError("Invalid or expired invitation token.")

    user = db.get(User, claimed.user_id)
    if user is None:
        raise InvalidAccountTokenError("Invalid or expired invitation token.")

    if username is not None and username.strip() and username.strip() != user.username:
        raise InvalidAccountTokenError("Invalid or expired invitation token.")

    user.password_hash = hash_password(password)
    user.is_active = True
    user.must_change_password = False
    user.token_version = int(user.token_version) + 1
    db.flush()

    managed = (
        user_repo.list_manager_assignments(db, user.id)
        if user.role == "manager"
        else []
    )
    return serialize_user(user, managed)


def update_user_db(
    db: Session,
    principal: Principal,
    user_id: int,
    *,
    email: Any = _UNSET,
    employee_id: Any = _UNSET,
    department: Any = _UNSET,
    is_active: Any = _UNSET,
) -> Dict[str, Any]:
    """Update permitted attributes on an existing user account (hr_admin only).

    Role changes are intentionally disallowed here to prevent privilege escalation.
    """
    require_permission(principal, Permission.USERS_MANAGE)
    user = user_repo.get_user_by_id(db, user_id, principal)
    if user is None:
        raise AccountNotFoundError("User account not found.")

    if email is not _UNSET:
        clean_email = _normalize_email(email)
        if clean_email != user.email:
            if clean_email is not None:
                existing = user_repo.get_user_by_email(db, clean_email)
                if existing is not None and existing.id != user.id:
                    raise AccountConflictError("Email address is already in use.")
            user.email = clean_email

    if employee_id is not _UNSET:
        if employee_id is not None:
            if (
                not isinstance(employee_id, int)
                or isinstance(employee_id, bool)
                or employee_id <= 0
            ):
                raise AccountValidationError("employee_id must be a positive integer.")
            if not user_repo.employee_exists(db, employee_id):
                raise AccountValidationError("Referenced employee does not exist.")
            existing = user_repo.get_user_by_employee_id(db, employee_id)
            if existing is not None and existing.id != user.id:
                raise AccountConflictError(
                    "Employee is already linked to another user account."
                )
        user.employee_id = employee_id

    if department is not _UNSET:
        user.department = _normalize_department(department)

    if is_active is not _UNSET:
        new_active = bool(is_active)
        if not new_active and user.username == principal.username:
            raise AccountValidationError("You cannot deactivate your own account.")
        if user.is_active and not new_active:
            if user.role == "hr_admin":
                deactivated = user_repo.deactivate_hr_admin_atomic(db, user.id)
                if not deactivated:
                    raise AccountValidationError(
                        "Cannot deactivate the last active hr_admin account."
                    )
                user = user_repo.get_user_by_id(db, user_id, principal)
                if user is None:
                    raise AccountNotFoundError("User account not found.")
            else:
                user.token_version = int(user.token_version) + 1
                user.is_active = False
        else:
            user.is_active = new_active

    try:
        db.flush()
    except IntegrityError as exc:
        raise AccountConflictError("Account conflicts with an existing record.") from exc

    managed = (
        user_repo.list_manager_assignments(db, user.id)
        if user.role == "manager"
        else []
    )
    return serialize_user(user, managed)


def set_user_active_db(
    db: Session,
    principal: Principal,
    user_id: int,
    *,
    is_active: bool,
) -> Dict[str, Any]:
    return update_user_db(db, principal, user_id, is_active=is_active)


def assign_manager_employee_db(
    db: Session,
    principal: Principal,
    *,
    manager_user_id: int,
    employee_id: int,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    manager = user_repo.get_user_by_id(db, manager_user_id, principal)
    if manager is None:
        raise AccountNotFoundError("Manager account not found.")
    if manager.role != "manager":
        raise AccountValidationError("Target account must have role 'manager'.")
    if not user_repo.employee_exists(db, employee_id):
        raise AccountValidationError("Referenced employee does not exist.")
    if user_repo.get_manager_assignment(db, manager.id, employee_id) is not None:
        raise AccountConflictError("Employee is already assigned to this manager.")

    user_repo.add_manager_assignment(db, manager.id, employee_id)
    return {
        "manager_user_id": manager.id,
        "managed_employee_ids": user_repo.list_manager_assignments(db, manager.id),
    }


def remove_manager_employee_db(
    db: Session,
    principal: Principal,
    *,
    manager_user_id: int,
    employee_id: int,
) -> Dict[str, Any]:
    require_permission(principal, Permission.USERS_MANAGE)
    manager = user_repo.get_user_by_id(db, manager_user_id, principal)
    if manager is None:
        raise AccountNotFoundError("Manager account not found.")
    if manager.role != "manager":
        raise AccountValidationError("Target account must have role 'manager'.")

    removed = user_repo.remove_manager_assignment(db, manager.id, employee_id)
    if not removed:
        raise AccountNotFoundError("Manager-employee assignment not found.")
    return {
        "manager_user_id": manager.id,
        "managed_employee_ids": user_repo.list_manager_assignments(db, manager.id),
    }


def change_password_db(
    db: Session,
    principal: Principal,
    *,
    current_password: str,
    new_password: str,
) -> Dict[str, Any]:
    """Authenticated user changes their own password and invalidates all active tokens."""
    user = user_repo.get_user_by_username(db, principal.username)
    if user is None or not user.is_active:
        raise AuthenticationError("Authentication required.")

    if not verify_password(current_password, user.password_hash):
        raise AuthenticationError("Current password is incorrect.")

    try:
        validate_password_strength(new_password)
    except ValueError as exc:
        raise AccountValidationError(str(exc)) from exc

    if current_password == new_password:
        raise AccountValidationError("New password must differ from current password.")

    user.password_hash = hash_password(new_password)
    user.must_change_password = False
    user.token_version = int(user.token_version) + 1
    db.flush()
    return {"status": "password_changed", "reauthentication_required": True}


def request_password_reset_db(
    db: Session,
    principal: Principal,
    user_id: int,
    *,
    expires_in_hours: int = DEFAULT_RESET_TTL_HOURS,
) -> Dict[str, Any]:
    """HR Admin issues a single-use password reset token for a user account."""
    require_permission(principal, Permission.USERS_MANAGE)
    if expires_in_hours < 1 or expires_in_hours > 72:
        raise AccountValidationError("expires_in_hours must be between 1 and 72.")

    user = user_repo.get_user_by_id(db, user_id, principal)
    if user is None:
        raise AccountNotFoundError("User account not found.")

    user_repo.lock_user_row_if_supported(db, user.id)
    user_repo.invalidate_unused_tokens(db, user_id=user.id, purpose="reset")
    raw_token = generate_secure_token()
    expires_at = datetime.now(timezone.utc) + timedelta(hours=expires_in_hours)
    user_repo.create_account_token(
        db,
        user_id=user.id,
        token_hash=hash_token(raw_token),
        purpose="reset",
        expires_at=expires_at,
    )
    return {
        "user_id": user.id,
        "reset_token": raw_token,
        "expires_at": expires_at.isoformat(),
    }


def complete_password_reset_db(
    db: Session,
    *,
    token: str,
    new_password: str,
) -> Dict[str, Any]:
    """Redeem a single-use reset token, update password, and revoke existing JWTs."""
    if not token or not isinstance(token, str) or not token.strip():
        raise InvalidAccountTokenError("Invalid or expired reset token.")
    try:
        validate_password_strength(new_password)
    except ValueError as exc:
        raise AccountValidationError(str(exc)) from exc

    claimed = user_repo.consume_account_token_atomic(
        db,
        token_hash=hash_token(token.strip()),
        purpose="reset",
    )
    if claimed is None:
        raise InvalidAccountTokenError("Invalid or expired reset token.")

    user = db.get(User, claimed.user_id)
    if user is None:
        raise InvalidAccountTokenError("Invalid or expired reset token.")

    user.password_hash = hash_password(new_password)
    user.must_change_password = False
    user.token_version = int(user.token_version) + 1
    db.flush()
    return {"status": "password_reset"}
