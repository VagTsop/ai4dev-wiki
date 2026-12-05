"""The engine and the session factory.

Separate from dependencies/db.py on purpose. That module is about FastAPI: it
defines the dependency that hands an endpoint a session. This one is about the
database, and importing it pulls in no web framework, so a CLI, a migration or a
scheduled job can open a session without depending on how the API is served.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from core.config import settings

# pool_pre_ping checks a pooled connection is still alive before handing it out,
# which matters when the database restarts under a long-running application.
engine = create_engine(settings.database_url, pool_pre_ping=True)

# expire_on_commit=False keeps objects readable after commit, so a caller can
# still build its response from them without a second round trip.
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

__all__ = ["Session", "SessionLocal", "engine"]
