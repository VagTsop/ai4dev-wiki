# The application image: Python, the packages installed with uv, then the code.
#
# The order of the steps is the whole point. Docker caches each one and reuses
# it while its inputs are unchanged, so the slow step — resolving and
# installing the dependencies — must come before the code is copied in.
# Otherwise every edit to a router reinstalls FastAPI.

FROM python:3.13-slim

# uv comes from its own published image rather than being installed with pip:
# one copied binary, pinned to a version, and nothing added to the Python
# environment that the application will run in.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

# Only the dependency files first. --locked installs exactly the versions in
# uv.lock and fails if the lock file disagrees with pyproject.toml, so an image
# can never be built from dependencies nobody resolved. --no-dev leaves pytest
# out: the tests do not run in here.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Then the code, which changes on every commit.
COPY alembic.ini ./
COPY alembic ./alembic
COPY core ./core
COPY dependencies ./dependencies
COPY models ./models
COPY repositories ./repositories
COPY routers ./routers
COPY schemas ./schemas
COPY services ./services
COPY evaluation ./evaluation
COPY main.py exception_handlers.py ./

# Put the virtual environment first on the path so alembic and fastapi can be
# called directly, without `uv run` in front of every command.
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

# Migrations first, then the server. The application deliberately does not
# create its tables on import — that hides a forgotten migration until the
# column it needs is missing — so something has to run them, and startup is the
# honest place for it.
#
# `fastapi run` is production mode: no auto-reload. 0.0.0.0 because a server
# bound to localhost inside a container is reachable from nowhere.
CMD ["sh", "-c", "alembic upgrade head && fastapi run main.py --host 0.0.0.0 --port 8000"]
