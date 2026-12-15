from collections.abc import AsyncIterator
from datetime import datetime
import json
import time
from typing import Any, Literal
import uuid

import httpx

from app.providers.base import Provider, ProviderError
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
)

_MID_STREAM_ERROR_JSON = json.dumps(
    {
        "error": {
            "message": "stream interrupted",
            "type": "upstream_error",
            "code": "stream_interrupted",
        }
    }
)

FinishReason = Literal["stop", "length", "content_filter", "tool_calls", "function_call"]


def _parse_created_at(value: object) -> int:
    """Convert Ollama's ISO-8601 timestamp into Unix epoch seconds."""
    if isinstance(value, str) and value:
        try:
            normalized = value.replace("Z", "+00:00")
            return int(datetime.fromisoformat(normalized).timestamp())
        except ValueError:
            pass
    return int(time.time())


def _map_finish_reason(done_reason: object, done: bool = True) -> FinishReason | None:
    if not done:
        return None
    if done_reason == "length":
        return "length"
    return "stop"


def to_ollama_request(
    request: ChatCompletionRequest,
    model: str,
    stream: bool,
) -> dict[str, Any]:
    """Translate an OpenAI ChatCompletionRequest into Ollama /api/chat JSON.

    WHY isolate this mapper:
    Ollama uses its own schema (`options.num_predict` instead of `max_tokens`,
    and `options.temperature`), and ignores client model names here so local
    OLLAMA_MODEL is always used.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": message.role, "content": message.content}
            for message in request.messages
        ],
        "stream": stream,
    }

    options: dict[str, Any] = {}
    if request.temperature is not None:
        options["temperature"] = request.temperature
    if request.max_tokens is not None:
        options["num_predict"] = request.max_tokens
    if request.top_p is not None:
        options["top_p"] = request.top_p
    if options:
        payload["options"] = options

    return payload


def from_ollama_response(
    data: dict[str, Any],
    fallback_model: str,
) -> ChatCompletionResponse:
    """Translate a non-streaming Ollama /api/chat response into OpenAI format."""
    message = data.get("message")
    if not isinstance(message, dict):
        raise ValueError("Missing 'message' object in Ollama response")

    role = str(message.get("role") or "assistant")
    content = str(message.get("content") or "")
    if role not in ("system", "user", "assistant", "tool"):
        role = "assistant"

    prompt_tokens = int(data.get("prompt_eval_count") or 0)
    completion_tokens = int(data.get("eval_count") or 0)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        object="chat.completion",
        created=_parse_created_at(data.get("created_at")),
        model=str(data.get("model") or fallback_model),
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role=role, content=content),  # type: ignore[arg-type]
                finish_reason=_map_finish_reason(
                    data.get("done_reason"), done=bool(data.get("done", True))
                ),
            )
        ],
        usage=ChatUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def from_ollama_stream_chunk(
    data: dict[str, Any],
    chunk_id: str,
    created: int,
    fallback_model: str,
    include_role: bool = False,
) -> list[str]:
    """Translate one Ollama NDJSON object into OpenAI-format SSE chunk strings."""
    model = str(data.get("model") or fallback_model)
    done = bool(data.get("done", False))
    message = data.get("message") if isinstance(data.get("message"), dict) else {}
    content = str(message.get("content") or "")

    events: list[str] = []

    if content or not done:
        delta: dict[str, str] = {"content": content}
        if include_role:
            delta["role"] = "assistant"
        chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": None,
                }
            ],
        }
        events.append(f"data: {json.dumps(chunk)}\n\n")

    if done:
        final_chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
        events.append(f"data: {json.dumps(final_chunk)}\n\n")

        if "prompt_eval_count" in data or "eval_count" in data:
            prompt_tokens = int(data.get("prompt_eval_count") or 0)
            completion_tokens = int(data.get("eval_count") or 0)
            usage_chunk = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
            events.append(f"data: {json.dumps(usage_chunk)}\n\n")

    return events


class OllamaProvider(Provider):
    """Adapter for Ollama's native /api/chat endpoint using httpx.

    WHY an adapter over native /api/chat:
    Instead of relying on an OpenAI-compatible shim, this translates OpenAI
    requests and responses (including NDJSON -> SSE streaming) explicitly so
    any backend with a different API format can fit the Provider interface.
    """

    name: str = "ollama"

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:1b",
        timeout: httpx.Timeout | None = None,
    ) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout or httpx.Timeout(timeout=120.0, connect=5.0)

    def _map_transport_error(self, exc: httpx.HTTPError) -> ProviderError:
        # Never include str(exc) because httpx errors contain internal URLs.
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError(
                status_code=504,
                message="Upstream request timed out",
                error_type="timeout_error",
                retryable=True,
                code="upstream_timeout",
            )
        return ProviderError(
            status_code=502,
            message="Upstream connection error",
            error_type="api_connection_error",
            retryable=True,
            code="upstream_connection_error",
        )

    def _map_error_status(self, status: int) -> ProviderError:
        # Never leak upstream body text or internal URLs to callers.
        if status == 404:
            return ProviderError(
                status_code=502,
                message="Upstream model not found",
                error_type="api_error",
                retryable=False,
                code="upstream_model_not_found",
            )
        if status == 400:
            return ProviderError(
                status_code=400,
                message="Bad request to upstream provider",
                error_type="invalid_request_error",
                retryable=False,
                code="invalid_request_error",
            )
        if status == 429:
            return ProviderError(
                status_code=429,
                message="Upstream rate limit exceeded",
                error_type="rate_limit_error",
                retryable=True,
                code="rate_limit_exceeded",
            )
        if 500 <= status < 600:
            return ProviderError(
                status_code=502,
                message="Upstream provider error",
                error_type="api_error",
                retryable=True,
                code="upstream_server_error",
            )
        return ProviderError(
            status_code=502,
            message="Upstream provider error",
            error_type="api_error",
            retryable=False,
            code="upstream_error",
        )

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Send a non-streaming request to Ollama /api/chat and return OpenAI format."""
        url = f"{self._base_url}/api/chat"
        payload = to_ollama_request(request, model=self._model, stream=False)

        try:
            response = await self._client.post(
                url, json=payload, timeout=self._timeout
            )
        except httpx.HTTPError as exc:
            raise self._map_transport_error(exc) from exc

        if response.status_code != 200:
            raise self._map_error_status(response.status_code)

        try:
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Ollama response must be a JSON object")
            return from_ollama_response(data, fallback_model=self._model)
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError(
                status_code=502,
                message="Invalid response from upstream provider",
                error_type="api_error",
                retryable=False,
                code="invalid_upstream_response",
            ) from exc

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        """Stream NDJSON from Ollama /api/chat and yield OpenAI SSE chunks."""
        url = f"{self._base_url}/api/chat"
        payload = to_ollama_request(request, model=self._model, stream=True)

        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        started_streaming = False
        sent_stop_chunk = False
        first_chunk = True

        try:
            async with self._client.stream(
                "POST", url, json=payload, timeout=self._timeout
            ) as response:
                if response.status_code != 200:
                    raise self._map_error_status(response.status_code)

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue

                    data = json.loads(line)
                    if not isinstance(data, dict) or "error" in data:
                        raise ValueError("Invalid or error NDJSON frame from Ollama")

                    events = from_ollama_stream_chunk(
                        data,
                        chunk_id=chunk_id,
                        created=created,
                        fallback_model=self._model,
                        include_role=first_chunk,
                    )
                    first_chunk = False
                    for event in events:
                        started_streaming = True
                        yield event

                    if data.get("done"):
                        sent_stop_chunk = True
                        break

            if not sent_stop_chunk:
                final_events = from_ollama_stream_chunk(
                    {"done": True, "model": self._model},
                    chunk_id=chunk_id,
                    created=created,
                    fallback_model=self._model,
                )
                for event in final_events:
                    yield event

            yield "data: [DONE]\n\n"
        except ProviderError:
            raise
        except Exception as exc:
            if not started_streaming:
                if isinstance(exc, httpx.HTTPError):
                    raise self._map_transport_error(exc) from exc
                raise ProviderError(
                    status_code=502,
                    message="Upstream provider error",
                    error_type="api_error",
                    retryable=False,
                    code="invalid_upstream_response",
                ) from exc

            yield f"data: {_MID_STREAM_ERROR_JSON}\n\n"
            yield "data: [DONE]\n\n"
