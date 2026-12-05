"""Every setting in one place, declared and validated at startup.

Reading os.getenv wherever a value happens to be needed spreads defaults across
the codebase and makes it impossible to see what the application is configured
with. Everything is declared here as a typed field instead, so a wrong value
stops the application immediately rather than on the first request that needs it.

The class is the same Pydantic as the request and response schemas, with one
addition: BaseSettings fills the fields from the environment and from .env.
"""
from typing import Annotated

from dotenv import load_dotenv
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# BaseSettings reads .env on its own, but LiteLLM reads os.environ directly: it
# finds ANTHROPIC_API_KEY by convention from the anthropic/ prefix, and reads
# LITELLM_LOCAL_MODEL_COST_MAP the moment it is imported. load_dotenv puts the
# file into the environment as well, so that lookup keeps working. This is the
# price of letting the library find the keys instead of passing them to it.
load_dotenv()

# Which environment variable holds the key for each provider. LiteLLM finds these
# itself from the model prefix, so the application never passes a key to it; the
# map exists so that /health can report what is configured without guessing.
PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


class Settings(BaseSettings):
    # extra="ignore" because .env also holds variables that LiteLLM reads
    # directly, such as LITELLM_LOCAL_MODEL_COST_MAP, which are not fields here.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Provider keys. Declared so that /health can tell a configured key from a
    # missing one, never to pass them to LiteLLM.
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None

    # Models, in LiteLLM form: <provider>/<model name>
    default_model: str = Field(
        default="anthropic/claude-haiku-5-5", validation_alias="MODEL"
    )
    local_model: str | None = Field(default=None, validation_alias="MODEL_LOCAL")
    openrouter_free_model: str | None = Field(
        default=None, validation_alias="MODEL_OPENROUTER_FREE"
    )
    # NoDecode because a list field is read from the environment as JSON by
    # default. Without it, COMPARE_MODELS=a,b fails at startup inside the
    # settings source, before any validator of ours gets to see the string.
    compare_models: Annotated[list[str], NoDecode] = Field(
        default_factory=list, validation_alias="COMPARE_MODELS"
    )

    ollama_base_url: str = "http://localhost:11434"

    # The driver is named in the URL: postgresql+psycopg means psycopg 3.
    database_url: str = "postgresql+psycopg://ai4dev:ai4dev@localhost:5433/ai4dev"

    # How many stored messages are replayed to the model on each turn. Without a
    # ceiling the prompt grows with the conversation and every turn costs more
    # than the one before it. Even, so a question is never replayed without its
    # answer, and at least 2 so there is always one exchange of context.
    max_history_messages: int = Field(default=20, ge=2, multiple_of=2)

    @field_validator("compare_models", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Split a comma-separated COMPARE_MODELS into a list."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @model_validator(mode="after")
    def _default_compare_models(self) -> "Settings":
        """With nothing configured, /compare still has something to compare."""
        if not self.compare_models:
            self.compare_models = [self.default_model]
        return self

    @property
    def catalogue_models(self) -> list[str]:
        """Models worth listing in /models even when they are never called."""
        configured = (self.default_model, self.local_model, self.openrouter_free_model)
        return [name for name in configured if name]

    def api_key(self, provider: str) -> str | None:
        """The configured key for a provider, or None when absent or empty."""
        if provider not in PROVIDER_KEYS:
            return None
        value = getattr(self, f"{provider}_api_key", None)
        return value.strip() or None if value else None


settings = Settings()
