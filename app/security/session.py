"""Shared session-state authentication helpers for the Streamlit frontend.

Uses PostgreSQL/SQLite database authentication (`authenticate_user_db` and
`verify_access_token_db`) with no silent fallback to `AUTH_USERS_JSON`.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

from sqlalchemy.orm import Session

from app.db.session import db_session
from app.security.auth import (
    AuthConfigError,
    AuthenticationError,
    Principal,
    authenticate_user_db,
    create_access_token,
    verify_access_token_db,
)

SESSION_TOKEN_KEY = "auth_token"


def get_authenticated_principal(
    session_state: MutableMapping[str, Any],
    db: Optional[Session] = None,
) -> Optional[Principal]:
    """Return verified Principal from session state, validated against current DB state."""
    token = session_state.get(SESSION_TOKEN_KEY)
    if not token:
        return None
    try:
        if db is not None:
            return verify_access_token_db(db, token)
        with db_session() as session:
            return verify_access_token_db(session, token)
    except (AuthenticationError, AuthConfigError):
        logout_session(session_state)
        return None


def login_session(
    session_state: MutableMapping[str, Any],
    username: str,
    password: str,
    db: Optional[Session] = None,
) -> Principal:
    """Authenticate credentials against the database and store a signed access token."""
    if db is not None:
        principal = authenticate_user_db(db, username, password)
        token = create_access_token(principal)
        session_state[SESSION_TOKEN_KEY] = token
        return principal

    with db_session() as session:
        principal = authenticate_user_db(session, username, password)
        token = create_access_token(principal)
        session.commit()
    session_state[SESSION_TOKEN_KEY] = token
    return principal


def logout_session(session_state: MutableMapping[str, Any]) -> None:
    """Clear authentication state from the session."""
    session_state.pop(SESSION_TOKEN_KEY, None)
