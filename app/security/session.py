"""Shared session-state authentication helpers for the Streamlit frontend.

Keeps login/expiry/logout logic cleanly testable outside a live Streamlit server.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

from app.security.auth import (
    AuthConfigError,
    AuthenticationError,
    Principal,
    authenticate_user,
    create_access_token,
    verify_access_token,
)

SESSION_TOKEN_KEY = "auth_token"


def get_authenticated_principal(
    session_state: MutableMapping[str, Any],
) -> Optional[Principal]:
    """Return verified Principal from session state, clearing expired/invalid tokens."""
    token = session_state.get(SESSION_TOKEN_KEY)
    if not token:
        return None
    try:
        return verify_access_token(token)
    except (AuthenticationError, AuthConfigError):
        logout_session(session_state)
        return None


def login_session(
    session_state: MutableMapping[str, Any],
    username: str,
    password: str,
) -> Principal:
    """Authenticate credentials and store a signed access token in session state."""
    principal = authenticate_user(username, password)
    token = create_access_token(principal)
    session_state[SESSION_TOKEN_KEY] = token
    return principal


def logout_session(session_state: MutableMapping[str, Any]) -> None:
    """Clear authentication state from the session."""
    session_state.pop(SESSION_TOKEN_KEY, None)
