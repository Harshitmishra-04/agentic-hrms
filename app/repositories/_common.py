"""Shared pagination, sorting, and SQL-level RBAC helpers for repositories."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from sqlalchemy import ColumnElement, false

from app.security.auth import AuthenticationError, AuthorizationError, Principal, VALID_ROLES

DEFAULT_LIMIT = 50
MAX_LIMIT = 200


def validate_pagination(limit: int = DEFAULT_LIMIT, offset: int = 0) -> Tuple[int, int]:
    """Validate pagination parameters and enforce a sensible upper bound."""
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > MAX_LIMIT:
        raise ValueError(f"limit must be an integer between 1 and {MAX_LIMIT}.")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("offset must be a non-negative integer.")
    return limit, offset


def validate_sort_field(sort_by: str, allowed_fields: Sequence[str]) -> str:
    """Validate sort field against an explicit allowlist."""
    if sort_by not in allowed_fields:
        raise ValueError(
            f"Unsupported sort field '{sort_by}'. Allowed: {sorted(allowed_fields)}"
        )
    return sort_by


def require_authenticated(principal: Optional[Principal]) -> Principal:
    if not isinstance(principal, Principal) or principal.role not in VALID_ROLES:
        raise AuthenticationError("Authentication required.")
    return principal


def require_hr_admin(principal: Optional[Principal]) -> Principal:
    verified = require_authenticated(principal)
    if verified.role != "hr_admin":
        raise AuthorizationError("This operation is restricted to hr_admin.")
    return verified


def employee_scope_clause(column, principal: Optional[Principal]) -> Optional[ColumnElement[bool]]:
    """Return a SQL WHERE clause restricting `column` to the principal's allowed scope.

    Returns None only for `hr_admin` (unrestricted org scope).
    """
    verified = require_authenticated(principal)
    if verified.role == "hr_admin":
        return None
    if verified.role == "manager":
        ids = set(verified.managed_employee_ids)
        if verified.employee_id is not None:
            ids.add(verified.employee_id)
        if not ids:
            return false()
        return column.in_(sorted(ids))
    if verified.role == "employee":
        if verified.employee_id is None:
            return false()
        return column == verified.employee_id
    return false()
