"""Every setting in one place.

Reading os.getenv wherever a value happens to be needed spreads defaults across
the codebase and makes it impossible to see what the application is configured
with. Everything is read here, once, and imported from here.
"""
import os

from dotenv import load_dotenv

load_dotenv()


def _csv(name: str, default: str = "") -> list[str]:
    return [part.strip() for part in os.getenv(name, default).split(",") if part.strip()]


# Models
DEFAULT_MODEL = os.getenv("MODEL", "anthropic/claude-haiku-5-5")
COMPARE_MODELS = _csv("COMPARE_MODELS", DEFAULT_MODEL)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Database. The driver is named in the URL: postgresql+psycopg means psycopg 3.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://ai4dev:ai4dev@localhost:5433/ai4dev",
)

# Which environment variable holds the key for each provider
PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

# Other model names worth listing in /models even when never called
EXTRA_MODEL_KEYS = ("MODEL", "MODEL_LOCAL", "MODEL_OPENROUTER_FREE")


def api_key(provider: str) -> str | None:
    """The configured key for a provider, or None when it is absent or empty."""
    env_var = PROVIDER_KEYS.get(provider)
    if not env_var:
        return None
    return os.getenv(env_var, "").strip() or None
