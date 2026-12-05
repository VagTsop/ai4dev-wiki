"""One database session per request, opened and closed by FastAPI.

get_db is a dependency with yield: everything before the yield runs before the
endpoint, everything after it runs once the response has been sent, whether the
endpoint succeeded or raised. That is what guarantees the session is closed.

The engine and the session factory live in core/database.py, so that code with no
web request behind it can open a session without importing FastAPI through here.
"""
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from core.database import SessionLocal


def get_db() -> Iterator[Session]:
    with SessionLocal() as db:
        yield db


SessionDep = Annotated[Session, Depends(get_db)]
