from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """A single message in the conversation history."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    """Subset of OpenAI's /v1/chat/completions request schema.

    WHY explicit Pydantic models with extra="allow":
    Validating core fields at the edge gives callers clear 422 errors for
    malformed payloads before spending time or money calling an LLM, while
    extra="allow" lets additional OpenAI parameters pass through untouched.
    """

    model_config = ConfigDict(extra="allow")

    model: str | None = Field(default=None, description="Target model name")
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stream: bool = False
    stream_options: dict[str, Any] | None = None


class ChatCompletionChoice(BaseModel):
    """One generated completion candidate."""

    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length", "content_filter", "tool_calls", "function_call"] | None = "stop"


class ChatUsage(BaseModel):
    """Token accounting returned in OpenAI's standard format."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible /v1/chat/completions response schema.

    WHY match OpenAI's exact JSON shape:
    Official SDKs (openai-python, LangChain, etc.) expect these exact fields
    (`id`, `object`, `created`, `model`, `choices`, `usage`). Matching them lets
    clients switch to our gateway by changing only `base_url`.
    """

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatUsage | None = None


class HealthResponse(BaseModel):
    """Response model for the liveness/readiness endpoint."""

    status: Literal["ok"] = "ok"
    service: str
