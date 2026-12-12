import httpx
from pydantic import SecretStr, ValidationError

from app.providers.base import Provider, ProviderError
from app.schemas import ChatCompletionRequest, ChatCompletionResponse


def _extract_openai_error(
    response: httpx.Response,
    default_message: str,
) -> tuple[str, str | None, str | None]:
    """Safely extract (message, error_type, code) from an OpenAI error body."""
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
        return (text or default_message, None, None)

    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        err = data["error"]
        message = str(err.get("message") or default_message)
        error_type = err.get("type")
        code = err.get("code")
        return (
            message,
            str(error_type) if error_type is not None else None,
            str(code) if code is not None else None,
        )

    return (default_message, None, None)


class OpenAIProvider(Provider):
    """Direct httpx client for OpenAI's /v1/chat/completions endpoint.

    WHY httpx directly instead of the openai SDK:
    Calling the REST API with httpx keeps the exact HTTP request, headers,
    timeouts, and error mapping explicit and easy to inspect while learning.
    """

    name: str = "openai"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: SecretStr,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini",
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Forward a non-streaming chat request to OpenAI and map errors."""
        payload = request.model_dump(exclude_none=True)
        model = (request.model or "").strip()
        payload["model"] = model if model else self._default_model

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        try:
            response = await self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                status_code=504,
                message="Upstream request timed out",
                error_type="timeout_error",
                retryable=True,
                code="upstream_timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                status_code=502,
                message="Upstream connection error",
                error_type="api_connection_error",
                retryable=True,
                code="upstream_connection_error",
            ) from exc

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

    def _map_error_response(self, response: httpx.Response) -> ProviderError:
        """Convert non-200 OpenAI HTTP responses into normalized ProviderErrors."""
        status = response.status_code

        # WHY hide upstream 401 details:
        # OpenAI's 401 body includes partial API key text. Replacing it with a
        # generic 502 prevents leaking credentials or upstream auth details.
        if status == 401:
            return ProviderError(
                status_code=502,
                message="Upstream authentication failed",
                error_type="authentication_error",
                retryable=False,
                code="upstream_auth_failed",
            )

        if status == 429:
            message, error_type, code = _extract_openai_error(
                response, "Upstream rate limit exceeded"
            )
            return ProviderError(
                status_code=429,
                message=message,
                error_type=error_type or "rate_limit_error",
                retryable=True,
                code=code or "rate_limit_exceeded",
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
            message, error_type, code = _extract_openai_error(
                response, "Bad request to upstream provider"
            )
            return ProviderError(
                status_code=400,
                message=message,
                error_type=error_type or "invalid_request_error",
                retryable=False,
                code=code or "invalid_request_error",
            )

        message, error_type, code = _extract_openai_error(
            response, f"Upstream request failed with status {status}"
        )
        return ProviderError(
            status_code=status,
            message=message,
            error_type=error_type or "api_error",
            retryable=False,
            code=code or "upstream_error",
        )
