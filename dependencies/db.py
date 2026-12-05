"""One database session per request, opened and closed by FastAPI.

get_db is a dependency with yield: everything before the yield runs before the
endpoint, everything after it runs once the response has been sent, whether the
endpoint succeeded or raised. That is what guarantees the session is closed.
"""
import logging
from typing import Annotated

from fastapi import Depends
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from core.config import DATABASE_URL
from models import Base

logger = logging.getLogger(__name__)

# pool_pre_ping checks a pooled connection is still alive before handing it out,
# which matters when the database restarts under a long-running application.
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
# expire_on_commit=False keeps objects readable after commit, so an endpoint can
# still build its response from them without a second round trip.
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def create_tables() -> bool:
    """Create anything missing. Returns False when the database is unreachable.

    A missing database is not fatal here: only the chat endpoints need it, and
    everything else should keep working while Postgres is down.
    """
    try:
        Base.metadata.create_all(engine)
    except SQLAlchemyError as exc:
        logger.warning("Database unavailable, chat endpoints will fail: %s", exc)
        return False
    return True


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


SessionDep = Annotated[Session, Depends(get_db)]
