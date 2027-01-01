"""One-time interactive CLI to bootstrap the first active hr_admin account.

Usage:
    python -m app.security.bootstrap_admin

Security guarantees:
  - Never accepts a password via command-line arguments.
  - Reads password securely via `getpass`.
  - Validates password strength before hashing.
  - Refuses to create a second active `hr_admin`.
  - Allows recovery creation when only inactive `hr_admin` accounts exist.
  - Never prints passwords, password hashes, or DATABASE_URL.

Operator warning:
  - Run this bootstrap command exactly once as a single serialized operation.
  - Do NOT invoke multiple bootstrap instances concurrently.
"""

from __future__ import annotations

import getpass
import sys
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.config import DatabaseConfigError
from app.db.models import User
from app.db.session import db_session, get_engine, reset_engine
from app.security.auth import hash_password, validate_password_strength


class BootstrapAdminError(RuntimeError):
    """Raised when initial hr_admin bootstrap cannot proceed safely."""


def bootstrap_admin_user(
    db: Session,
    username: str,
    password: str,
    email: Optional[str] = None,
) -> User:
    """Create the first active hr_admin user (employee_id=NULL) inside the caller's transaction."""
    clean_username = (username or "").strip()
    if not clean_username or any(ch.isspace() for ch in clean_username):
        raise ValueError("Username must be non-empty and contain no whitespace.")

    clean_email = email.strip() if email and email.strip() else None
    validate_password_strength(password)

    existing_admin = db.scalars(
        select(User.id).where(User.role == "hr_admin", User.is_active.is_(True))
    ).first()
    if existing_admin is not None:
        raise BootstrapAdminError(
            "An active hr_admin account already exists. Bootstrap refused."
        )

    existing_user = db.scalars(
        select(User.id).where(User.username == clean_username)
    ).first()
    if existing_user is not None:
        raise BootstrapAdminError(f"Username '{clean_username}' already exists.")

    if clean_email is not None:
        existing_email = db.scalars(
            select(User.id).where(User.email == clean_email)
        ).first()
        if existing_email is not None:
            raise BootstrapAdminError("Email address is already in use.")

    user = User(
        username=clean_username,
        email=clean_email,
        password_hash=hash_password(password),
        role="hr_admin",
        employee_id=None,
        department=None,
        is_active=True,
        must_change_password=False,
        token_version=0,
    )
    db.add(user)
    db.flush()
    return user


def main() -> int:
    try:
        # Fail fast if DB config is missing before prompting for password
        get_engine()
    except DatabaseConfigError as exc:
        print(f"Database configuration error: {exc}", file=sys.stderr)
        return 1

    print(
        "WARNING: Run first-admin bootstrap as a single serialized operation; "
        "do not run concurrently."
    )
    username = input("Admin username: ").strip()
    email_raw = input("Admin email (optional, press Enter to skip): ").strip()
    password = getpass.getpass("Admin password: ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        print("Error: Passwords do not match.", file=sys.stderr)
        reset_engine()
        return 1

    try:
        with db_session() as db:
            user = bootstrap_admin_user(db, username, password, email=email_raw or None)
            db.commit()
            print(f"Created initial active hr_admin account '{user.username}'.")
        return 0
    except (ValueError, BootstrapAdminError) as exc:
        print(f"Bootstrap failed: {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("Bootstrap failed due to a database error (transaction rolled back).", file=sys.stderr)
        return 1
    finally:
        reset_engine()


if __name__ == "__main__":
    raise SystemExit(main())
