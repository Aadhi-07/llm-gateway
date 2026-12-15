from collections.abc import AsyncIterator
import json
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from app.providers.base import Provider, ProviderError
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

_MID_STREAM_ERROR_JSON = json.dumps(
    {
        "error": {
            "message": "stream interrupted",
            "type": "upstream_error",
            "code": "stream_interrupted",
        }
    }
)


_NON_RETRYABLE_QUOTA_CODES = frozenset(
    {"insufficient_quota", "credit_balance_exhausted"}
)


def _parse_retry_after(value: str | None) -> float | None:
    """Parse numeric Retry-After header seconds if present and non-negative."""
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def _extract_upstream_error(
    response: httpx.Response,
    default_message: str,
) -> tuple[str, str | None, str | None]:
    """Safely extract (message, error_type, code) from an OpenAI-style error body."""
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
        return (text or default_message, None, None)

    # Some OpenAI-compatible backends (e.g. Gemini REST) wrap errors in a list.
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]

    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        err = data["error"]
        message = str(err.get("message") or default_message)
        error_type = err.get("type") or err.get("status")
        code = err.get("code")
        return (
            message,
            str(error_type) if error_type is not None else None,
            str(code) if code is not None else None,
        )

    text = response.text.strip()
    return (text[:300] if text else default_message, None, None)


class GeminiProvider(Provider):
    """Direct httpx client for Gemini's OpenAI-compatible chat endpoint.

    WHY this class stays generic:
    Even though it defaults to Google Gemini's OpenAI-compatible endpoint,
    it only relies on the standard OpenAI `/chat/completions` HTTP contract.
    Adding OpenAI, Groq, or another OpenAI-compatible backend later only
    requires creating another instance with different settings (`base_url`,
    `api_key`, `default_model`, `name`).

    WHY httpx directly instead of an SDK:
    Calling the REST API with httpx keeps the exact HTTP request, headers,
    timeouts, and error mapping explicit and easy to inspect while learning.
    """

    name: str = "gemini"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: SecretStr,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model: str = "gemini-3.5-flash-lite",
        name: str = "gemini",
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
        self.name = name

    def _build_payload(
        self, request: ChatCompletionRequest, stream: bool
    ) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        model = (request.model or "").strip()
        payload["model"] = model if model else self._default_model
        payload["stream"] = stream
        if stream:
            # Always request upstream usage on streams so the gateway can meter
            # real tokens; main.py strips it again unless the client asked for it.
            opts = dict(request.stream_options or {})
            opts["include_usage"] = True
            payload["stream_options"] = opts
        else:
            payload.pop("stream_options", None)
        return payload

    def _build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    def _map_transport_error(self, exc: httpx.HTTPError) -> ProviderError:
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

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Forward a non-streaming chat request upstream and map errors."""
        payload = self._build_payload(request, stream=False)
        url = f"{self._base_url}/chat/completions"
        headers = self._build_headers()

        try:
            response = await self._client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise self._map_transport_error(exc) from exc

        if response.status_code == 200:
            try:
                return ChatCompletionResponse.model_validate(response.json())
            except (ValueError, ValidationError) as exc:
                raise ProviderError(
                    status_code=502,
                    message="Invalid response from upstream provider",
                    error_type="api_error",
                    retryable=False,
                    code="invalid_upstream_response",
                ) from exc

        raise self._map_error_response(response)

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        """Forward a streaming chat request and yield raw SSE lines as they arrive.

        WHY check status before the first yield:
        Once the first chunk is yielded, FastAPI sends HTTP 200 SSE headers and
        cannot switch to a JSON error status. Raising ProviderError before
        yielding lets pre-stream failures return normal OpenAI-style JSON errors.
        """
        payload = self._build_payload(request, stream=True)
        url = f"{self._base_url}/chat/completions"
        headers = self._build_headers()

        started_streaming = False
        sent_done = False

        try:
            async with self._client.stream(
                "POST", url, json=payload, headers=headers
            ) as response:
                if response.status_code != 200:
                    if response.status_code != 401:
                        await response.aread()
                    raise self._map_error_response(response)

                async for line in response.aiter_lines():
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue

                    data = line[5:].lstrip()
                    if data == "[DONE]":
                        yield "data: [DONE]\n\n"
                        sent_done = True
                        break

                    started_streaming = True
                    yield f"data: {data}\n\n"

            if not sent_done:
                yield "data: [DONE]\n\n"
        except ProviderError:
            raise
        except Exception as exc:
            if not started_streaming:
                if isinstance(exc, httpx.HTTPError):
                    raise self._map_transport_error(exc) from exc
                raise ProviderError(
                    status_code=502,
                    message="Upstream connection error",
                    error_type="api_connection_error",
                    retryable=True,
                    code="upstream_connection_error",
                ) from exc

            # Mid-stream failure: headers are already sent, so emit one error
            # SSE event and [DONE] without leaking upstream error details.
            yield f"data: {_MID_STREAM_ERROR_JSON}\n\n"
            yield "data: [DONE]\n\n"

    def _map_error_response(self, response: httpx.Response) -> ProviderError:
        """Convert non-200 upstream HTTP responses into normalized ProviderErrors."""
        status = response.status_code

        # WHY hide upstream 401 details:
        # Upstream 401 bodies can include partial API key text. Replacing them
        # with a generic 502 prevents leaking credentials or auth details.
        if status == 401:
            return ProviderError(
                status_code=502,
                message="Upstream authentication failed",
                error_type="authentication_error",
                retryable=False,
                code="upstream_auth_failed",
            )

        if status == 429:
            message, error_type, code = _extract_upstream_error(
                response, "Upstream rate limit exceeded"
            )
            is_quota = code in _NON_RETRYABLE_QUOTA_CODES
            return ProviderError(
                status_code=429,
                message=message,
                error_type=error_type or "rate_limit_error",
                retryable=not is_quota,
                code=code or "rate_limit_exceeded",
                retry_after=_parse_retry_after(response.headers.get("Retry-After")),
            )

        if 500 <= status < 600:
            return ProviderError(
                status_code=502,
                message="Upstream provider error",
                error_type="api_error",
                retryable=True,
                code="upstream_server_error",
            )

        if status == 400:
            message, error_type, code = _extract_upstream_error(
                response, "Bad request to upstream provider"
            )
            return ProviderError(
                status_code=400,
                message=message,
                error_type=error_type or "invalid_request_error",
                retryable=False,
                code=code or "invalid_request_error",
            )

        message, error_type, code = _extract_upstream_error(
            response, f"Upstream request failed with status {status}"
        )
        return ProviderError(
            status_code=status,
            message=message,
            error_type=error_type or "api_error",
            retryable=False,
            code=code or "upstream_error",
        )
