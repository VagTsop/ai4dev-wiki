"""Environment checks: what is configured, what is reachable, what actually answers.

This is the service equivalent of the setup scripts in the course repository. It
answers the question you ask yourself every time something breaks: is my key
there, is the database up, is Ollama running, and does the model actually reply?
"""
import asyncio

import litellm
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from core.config import PROVIDER_KEYS, settings
from dependencies.db import engine
from services.llm import (
    LLMError,
    ask_model,
    list_models,
    local_model_names,
)

PROBE_TIMEOUT_SECONDS = 30


def providers() -> list[dict]:
    """Which provider keys are present in the environment."""
    return [
        {
            "name": name,
            "env_var": env_var,
            "key_configured": settings.api_key(name) is not None,
        }
        for name, env_var in PROVIDER_KEYS.items()
    ]


def database_status() -> dict:
    """Whether the database answers, and which version it is."""
    try:
        with engine.connect() as connection:
            version = connection.execute(text("SELECT version()")).scalar()
    except SQLAlchemyError as exc:
        return {"reachable": False, "version": None, "detail": str(exc)[:200]}
    return {"reachable": True, "version": version.split(" on ")[0], "detail": None}


async def ollama_status() -> dict:
    names = await local_model_names()
    return {
        "base_url": settings.ollama_base_url,
        "reachable": bool(names),
        "models": [name.split("/", 1)[1] for name in names],
    }


async def probe(model: str) -> dict:
    """Make the smallest possible real call, to see whether the route works.

    A failure is still informative. An authentication error means LiteLLM routed
    the request correctly and only the key is missing, which is exactly what you
    want to know about a provider you have not signed up for yet.
    """
    try:
        result = await asyncio.wait_for(
            ask_model("ping", model, max_tokens=1),
            timeout=PROBE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return {
            "model": model,
            "ok": False,
            "detail": f"No reply within {PROBE_TIMEOUT_SECONDS}s.",
        }
    except LLMError as exc:
        return {"model": model, "ok": False, "detail": f"{exc.status_code}: {exc.message}"}
    except Exception as exc:
        return {"model": model, "ok": False, "detail": f"Unexpected error: {exc}"}
    return {"model": model, "ok": True, "seconds": result["seconds"]}


async def report(run_probes: bool = False) -> dict:
    """Everything worth knowing about this installation."""
    models = await list_models()
    ollama = await ollama_status()
    database = database_status()

    probes = None
    degraded = not database["reachable"]
    if run_probes:
        probes = list(
            await asyncio.gather(*(probe(model["name"]) for model in models))
        )
        default = next((p for p in probes if p["model"] == settings.default_model), None)
        if default is not None and not default["ok"]:
            degraded = True
    elif not settings.default_model.startswith("ollama"):
        provider = settings.default_model.split("/")[0]
        if settings.api_key(provider) is None:
            degraded = True

    return {
        "status": "degraded" if degraded else "ok",
        "default_model": settings.default_model,
        "providers": providers(),
        "database": database,
        "ollama": ollama,
        "models_known": len(models),
        "cost_map_entries": len(litellm.model_cost),
        "probes": probes,
    }
