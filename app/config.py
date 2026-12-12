from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    WHY pydantic-settings:
    Twelve-Factor App best practice is to store config in the environment
    rather than in code. pydantic-settings validates types at startup so
    misconfigured env vars fail fast instead of crashing mid-request.
    """

    app_name: str = "llm-gateway"
    default_model: str = "gemini-3.5-flash-lite"
    log_level: str = "INFO"

    # WHY SecretStr:
    # SecretStr masks the API key as '**********' in repr(), logs, and
    # tracebacks so credentials are never accidentally leaked.
    gemini_api_key: SecretStr
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # WHY separate connect vs read timeouts:
    # A dead host should fail fast (5s connect), while a real LLM generating a
    # long reply needs time before sending the response body (60s read).
    request_timeout_connect: float = Field(default=5.0, gt=0)
    request_timeout_read: float = Field(default=60.0, gt=0)

    @field_validator("gemini_api_key")
    @classmethod
    def validate_gemini_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("GEMINI_API_KEY must not be empty")
        return value

    # Load from a local .env file if present (ignored in git).
    # Real environment variables always take precedence over .env.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Single shared settings instance imported across the app.
settings = Settings()
