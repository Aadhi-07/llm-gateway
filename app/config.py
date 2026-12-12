from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    WHY pydantic-settings:
    Twelve-Factor App best practice is to store config in the environment
    rather than in code. pydantic-settings validates types at startup so
    misconfigured env vars fail fast instead of crashing mid-request.
    """

    app_name: str = "llm-gateway"
    default_model: str = "gpt-4o-mini"
    log_level: str = "INFO"

    # Load from a local .env file if present (ignored in git).
    # Real environment variables always take precedence over .env.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Single shared settings instance imported across the app.
settings = Settings()
