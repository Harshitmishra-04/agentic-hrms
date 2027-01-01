"""CLI utility to generate password hashes for AUTH_USERS_JSON.

Usage:
    python -m app.security.hash_password
"""

from __future__ import annotations

import getpass

from app.security.auth import hash_password


def main() -> None:
    password = getpass.getpass("Enter password to hash: ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        raise SystemExit("Passwords do not match.")
    print(hash_password(password))


if __name__ == "__main__":
    main()
