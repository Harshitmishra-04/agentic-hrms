"""SQLAlchemy repository for users, manager assignments, and single-use account tokens."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional, Tuple

from sqlalchemy import exists, func, select, update
from sqlalchemy.orm import Session, aliased

from app.db.models import AccountToken, Employee, ManagerEmployeeAssignment, User
from app.repositories._common import (
    DEFAULT_LIMIT,
    require_hr_admin,
    validate_pagination,
)
from app.security.auth import Principal, VALID_ROLES


def list_users(
    db: Session,
    principal: Optional[Principal],
    *,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> Tuple[List[User], int]:
    """Return paginated users and total count (hr_admin only)."""
    require_hr_admin(principal)
    safe_limit, safe_offset = validate_pagination(limit, offset)

    filters = []
    if role is not None:
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported role filter '{role}'.")
        filters.append(User.role == role)
    if is_active is not None:
        filters.append(User.is_active.is_(bool(is_active)))

    total_stmt = select(func.count(User.id))
    rows_stmt = select(User).order_by(User.id.asc()).limit(safe_limit).offset(safe_offset)
    if filters:
        total_stmt = total_stmt.where(*filters)
        rows_stmt = rows_stmt.where(*filters)

    total = int(db.scalar(total_stmt) or 0)
    rows = list(db.scalars(rows_stmt).all())
    return rows, total


def get_user_by_id(
    db: Session,
    user_id: int,
    principal: Optional[Principal],
) -> Optional[User]:
    """Retrieve a single user by primary key (hr_admin only)."""
    require_hr_admin(principal)
    return db.get(User, int(user_id))


def get_user_by_username(db: Session, username: str) -> Optional[User]:
    return db.scalars(select(User).where(User.username == username)).first()


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    return db.scalars(select(User).where(User.email == email)).first()


def get_user_by_employee_id(db: Session, employee_id: int) -> Optional[User]:
    return db.scalars(select(User).where(User.employee_id == int(employee_id))).first()


def employee_exists(db: Session, employee_id: int) -> bool:
    return (
        db.scalars(
            select(Employee.employee_id).where(Employee.employee_id == int(employee_id))
        ).first()
        is not None
    )


def list_manager_assignments(db: Session, manager_user_id: int) -> List[int]:
    rows = db.scalars(
        select(ManagerEmployeeAssignment.employee_id)
        .where(ManagerEmployeeAssignment.manager_user_id == int(manager_user_id))
        .order_by(ManagerEmployeeAssignment.employee_id.asc())
    ).all()
    return [int(emp_id) for emp_id in rows]


def get_manager_assignment(
    db: Session,
    manager_user_id: int,
    employee_id: int,
) -> Optional[ManagerEmployeeAssignment]:
    return db.scalars(
        select(ManagerEmployeeAssignment).where(
            ManagerEmployeeAssignment.manager_user_id == int(manager_user_id),
            ManagerEmployeeAssignment.employee_id == int(employee_id),
        )
    ).first()


def add_manager_assignment(
    db: Session,
    manager_user_id: int,
    employee_id: int,
) -> ManagerEmployeeAssignment:
    assignment = ManagerEmployeeAssignment(
        manager_user_id=int(manager_user_id),
        employee_id=int(employee_id),
    )
    db.add(assignment)
    db.flush()
    return assignment


def remove_manager_assignment(
    db: Session,
    manager_user_id: int,
    employee_id: int,
) -> bool:
    existing = get_manager_assignment(db, manager_user_id, employee_id)
    if existing is None:
        return False
    db.delete(existing)
    db.flush()
    return True


def create_account_token(
    db: Session,
    *,
    user_id: int,
    token_hash: str,
    purpose: str,
    expires_at: datetime,
) -> AccountToken:
    token = AccountToken(
        user_id=int(user_id),
        token_hash=token_hash,
        purpose=purpose,
        expires_at=expires_at,
    )
    db.add(token)
    db.flush()
    return token


def invalidate_unused_tokens(
    db: Session,
    *,
    user_id: int,
    purpose: str,
    now: Optional[datetime] = None,
) -> int:
    """Mark all previously issued unused tokens for a user/purpose as consumed."""
    ts = now if now is not None else datetime.now(timezone.utc)
    result = db.execute(
        update(AccountToken)
        .where(
            AccountToken.user_id == int(user_id),
            AccountToken.purpose == purpose,
            AccountToken.used_at.is_(None),
        )
        .values(used_at=ts)
        .execution_options(synchronize_session=False)
    )
    return int(result.rowcount or 0)


def consume_account_token_atomic(
    db: Session,
    *,
    token_hash: str,
    purpose: str,
    now: Optional[datetime] = None,
) -> Optional[AccountToken]:
    """Atomically claim a valid, unused, unexpired token using a conditional UPDATE.

    Returns the claimed AccountToken only when exactly one row transitioned
    from used_at IS NULL to used_at = now, preventing concurrent double redemption.
    """
    ts = now if now is not None else datetime.now(timezone.utc)
    result = db.execute(
        update(AccountToken)
        .where(
            AccountToken.token_hash == token_hash,
            AccountToken.purpose == purpose,
            AccountToken.used_at.is_(None),
            AccountToken.expires_at > ts,
        )
        .values(used_at=ts)
        .execution_options(synchronize_session=False)
    )
    if (result.rowcount or 0) != 1:
        return None
    db.flush()
    db.expire_all()
    return db.scalars(
        select(AccountToken).where(AccountToken.token_hash == token_hash)
    ).first()


def get_valid_account_token(
    db: Session,
    *,
    token_hash: str,
    purpose: str,
    now: Optional[datetime] = None,
) -> Optional[AccountToken]:
    """Read-only lookup of a valid, unused, unexpired token (does not consume it)."""
    ts = now if now is not None else datetime.now(timezone.utc)
    return db.scalars(
        select(AccountToken).where(
            AccountToken.token_hash == token_hash,
            AccountToken.purpose == purpose,
            AccountToken.used_at.is_(None),
            AccountToken.expires_at > ts,
        )
    ).first()


def lock_active_hr_admins_if_supported(db: Session) -> None:
    """Acquire row locks on active hr_admin rows on PostgreSQL to serialize deactivations."""
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        db.execute(
            select(User.id)
            .where(User.role == "hr_admin", User.is_active.is_(True))
            .with_for_update()
        ).all()


def lock_user_row_if_supported(db: Session, user_id: int) -> None:
    """Acquire a row lock on the target user on PostgreSQL to serialize token issuance."""
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        db.execute(select(User.id).where(User.id == int(user_id)).with_for_update()).first()


def deactivate_hr_admin_atomic(db: Session, user_id: int) -> bool:
    """Atomically deactivate an active hr_admin only if another active hr_admin remains.

    Combines PostgreSQL `FOR UPDATE` row locking with an atomic conditional
    `UPDATE ... WHERE EXISTS (other active hr_admin)` compatible with both
    PostgreSQL and SQLite. Increments `token_version` atomically.
    """
    lock_active_hr_admins_if_supported(db)
    other = aliased(User)
    other_active_admin_exists = exists(
        select(1).where(
            other.role == "hr_admin",
            other.is_active.is_(True),
            other.id != int(user_id),
        )
    )
    result = db.execute(
        update(User)
        .where(
            User.id == int(user_id),
            User.role == "hr_admin",
            User.is_active.is_(True),
            other_active_admin_exists,
        )
        .values(is_active=False, token_version=User.token_version + 1)
    )
    if (result.rowcount or 0) != 1:
        return False
    db.flush()
    db.expire_all()
    return True
