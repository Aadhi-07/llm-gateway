from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.schemas import ChatCompletionRequest, ChatCompletionResponse


class ProviderError(Exception):
    """Normalized error raised by any LLM provider.

    WHY normalize provider errors:
    Each upstream API fails differently (OpenAI JSON errors, HTTP timeouts,
    socket errors). Translating them into one common exception lets the
    FastAPI layer return consistent OpenAI-style errors without knowing
    provider internals.
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: str,
        retryable: bool,
        code: str | None = None,
        retry_after: float | None = None,
        attempts: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.retryable = retryable
        self.code = code
        self.retry_after = retry_after
        self.attempts = attempts


class Provider(ABC):
    """Abstract interface that every LLM backend must implement.

    WHY an abstract base class:
    Depending on this interface instead of OpenAI directly lets us swap in
    fake providers during tests and add other backends (like Ollama) later
    without changing the HTTP route code.
    """

    name: str

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Send a non-streaming chat completion request and return OpenAI format."""
        ...

    @abstractmethod
    def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        """Stream raw SSE lines ('data: {...}\\n\\n') ending with 'data: [DONE]\\n\\n'."""
        ...
