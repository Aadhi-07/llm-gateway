from typing import Literal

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
    default_provider: str = "gemini"
    provider_order: str = "gemini,ollama"
    default_model: str = "gemini-3.5-flash-lite"
    log_level: str = "INFO"

    # WHY SecretStr:
    # SecretStr masks the API key as '**********' in repr(), logs, and
    # tracebacks so credentials are never accidentally leaked.
    gemini_api_key: SecretStr
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # PostgreSQL async connection URL (required for per-tenant keys and usage logs).
    database_url: str = "postgresql+asyncpg://gateway:CHANGE_ME@localhost:5432/gateway"

    # Admin API key protecting /admin/* endpoints; unset disables /admin/* (404).
    admin_api_key: SecretStr | None = None

    # Migration aid: allow legacy shared GATEWAY_API_KEY only when explicitly enabled.
    legacy_shared_key_enabled: bool = False
    gateway_api_key: SecretStr | None = None

    # Redis rate limits, concurrency caps, and daily request quotas
    redis_url: str = "redis://localhost:6379/0"
    redis_timeout_seconds: float = Field(default=0.2, gt=0)
    default_rpm_limit: int = Field(default=30, ge=1)
    default_daily_request_quota: int = Field(default=500, ge=1)
    default_max_concurrent: int = Field(default=3, ge=1)
    rate_limit_fail_mode: Literal["open", "closed"] = "open"

    # Local Ollama settings (runs on host; inside Docker use host.docker.internal)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"

    # WHY separate connect vs read timeouts:
    # A dead host should fail fast (5s connect), while a real LLM generating a
    # long reply needs time before sending the response body (60s read, or 120s
    # for slower local CPU inference on Ollama).
    request_timeout_connect: float = Field(default=5.0, gt=0)
    request_timeout_read: float = Field(default=60.0, gt=0)
    ollama_request_timeout_read: float = Field(default=120.0, gt=0)

    # Resilience settings (retries, circuit breaker, total request budget)
    max_retries: int = Field(default=2, ge=0)
    backoff_base_seconds: float = Field(default=0.5, gt=0)
    backoff_max_seconds: float = Field(default=4.0, gt=0)
    cb_failure_threshold: int = Field(default=3, ge=1)
    cb_cooldown_seconds: float = Field(default=30.0, gt=0)
    total_timeout_seconds: float = Field(default=90.0, gt=0)

    @property
    def provider_list(self) -> list[str]:
        """Parse comma-separated PROVIDER_ORDER into normalized provider names."""
        return [p.strip().lower() for p in self.provider_order.split(",") if p.strip()]

    @field_validator("gateway_api_key", "admin_api_key", mode="before")
    @classmethod
    def normalize_blank_secret(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @field_validator("database_url", "redis_url")
    @classmethod
    def validate_non_empty_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("URL setting must not be empty")
        return stripped

    @field_validator("rate_limit_fail_mode", mode="before")
    @classmethod
    def normalize_fail_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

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
