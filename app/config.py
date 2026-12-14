from pydantic import Field, SecretStr, field_validator, model_validator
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

    # Optional shared bearer key protecting /v1/* endpoints when exposed publicly.
    gateway_api_key: SecretStr | None = None
    # When true (e.g. InstaBox public-port mode), refuse to start without GATEWAY_API_KEY.
    require_gateway_api_key: bool = False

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

    @field_validator("gateway_api_key", mode="before")
    @classmethod
    def normalize_blank_gateway_key(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @field_validator("gemini_api_key")
    @classmethod
    def validate_gemini_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("GEMINI_API_KEY must not be empty")
        return value

    @model_validator(mode="after")
    def validate_required_gateway_api_key(self) -> "Settings":
        if self.require_gateway_api_key and self.gateway_api_key is None:
            raise ValueError(
                "GATEWAY_API_KEY is required when REQUIRE_GATEWAY_API_KEY=true; "
                "refusing to start without authentication."
            )
        return self

    # Load from a local .env file if present (ignored in git).
    # Real environment variables always take precedence over .env.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Single shared settings instance imported across the app.
settings = Settings()
