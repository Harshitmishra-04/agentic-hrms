"""SQLAlchemy database foundation for Agentic HRMS.

Importing this package does NOT validate DATABASE_URL or open any connection.
Configuration is validated lazily when an engine or session is requested.
"""

from app.db.base import Base
from app.db.config import (
    DatabaseConfig,
    DatabaseConfigError,
    get_database_config,
    normalize_database_url,
)
from app.db.session import (
    create_db_engine,
    db_session,
    get_db,
    get_engine,
    get_session_factory,
    reset_engine,
)

__all__ = [
    "Base",
    "DatabaseConfig",
    "DatabaseConfigError",
    "get_database_config",
    "normalize_database_url",
    "create_db_engine",
    "db_session",
    "get_db",
    "get_engine",
    "get_session_factory",
    "reset_engine",
]
