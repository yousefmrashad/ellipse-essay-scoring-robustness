"""Application settings, read from the environment (and .env locally).

Variable names in .env must match the field names below:
``OPENROUTER_API_KEY``, ``MODEL``, and ``ENDPOINT``.
See ``.env.example`` for a template. The API key is never given a
non-empty default: it must come from the environment, and the
OpenRouter client raises if it is missing when a call is attempted.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Secrets: fill in via .env or the environment, never in code.
    openrouter_api_key: str = ""

    # Generation, pinned for the scorer.
    # The endpoint is the provider endpoint slug (provider/variant),
    # pinned on every request with fallbacks off; see
    # openrouter_client.OpenRouterClient and dspy_prompt.build_lm.
    model: str = Field(default="deepseek/deepseek-v4.1-flash-1214", min_length=1)
    endpoint: str = Field(default="relace/prime", min_length=1)
    # Vendor-recommended sampling temperature for this model (model card:
    # temperature 1.0 with top_p 1.0). Temperature has no effect in
    # thinking mode, which is the provider default, so this records the
    # intended value explicitly, matching the frozen protocol (FREEZE.md).
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)


# One object, imported wherever settings are needed. Building it at
# import time means a malformed .env (for example an empty MODEL)
# fails immediately instead of on the first scoring call.
settings = Settings()
