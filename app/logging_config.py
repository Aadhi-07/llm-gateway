from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import re
import sys
from typing import Any
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Hold the active request's ID and tenant/key IDs across async calls without
# threading them through every function signature.
request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
tenant_id_ctx: ContextVar[str | None] = ContextVar("tenant_id", default=None)
api_key_id_ctx: ContextVar[str | None] = ContextVar("api_key_id", default=None)

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Safety net: strip common API key prefixes and Bearer tokens before writing logs.
_SECRET_PATTERN = re.compile(
    r"(?i)Bearer\s+\S+|gw_[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]+|AIza[A-Za-z0-9_-]+|AQ\.[A-Za-z0-9._-]{10,}"
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def redact_secrets(text: str) -> str:
    """Replace key-like tokens or Bearer headers with '[REDACTED]'."""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    return value


def resolve_request_id(header_value: str | None) -> str:
    """Return the client's X-Request-ID if valid, else generate a fresh UUID."""
    if header_value and _REQUEST_ID_PATTERN.fullmatch(header_value):
        return header_value
    return str(uuid.uuid4())


class RequestIdFilter(logging.Filter):
    """Inject request_id, tenant_id, and api_key_id from contextvars onto every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "request_id", None) is None:
            req_id = request_id_ctx.get()
            if req_id is not None:
                record.request_id = req_id
        if getattr(record, "tenant_id", None) is None:
            t_id = tenant_id_ctx.get()
            if t_id is not None:
                record.tenant_id = t_id
        if getattr(record, "api_key_id", None) is None:
            k_id = api_key_id_ctx.get()
            if k_id is not None:
                record.api_key_id = k_id
        return True


class _HealthAccessFilter(logging.Filter):
    """Drop /health access logs unless DEBUG logging is enabled."""

    def __init__(self, log_level: int) -> None:
        super().__init__()
        self._log_level = log_level

    def filter(self, record: logging.LogRecord) -> bool:
        if self._log_level > logging.DEBUG and "GET /health" in record.getMessage():
            return False
        return True


class JsonFormatter(logging.Formatter):
    """Format each LogRecord as one single-line JSON object with secret redaction.

    WHY structured JSON logging:
    Machine-readable JSON lines let tools like jq, Loki, or CloudWatch filter
    by request_id, latency_ms, or fallback_used without fragile regex parsing.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }

        req_id = getattr(record, "request_id", None) or request_id_ctx.get()
        if req_id is not None:
            payload["request_id"] = redact_secrets(str(req_id))

        tenant_id = getattr(record, "tenant_id", None) or tenant_id_ctx.get()
        if tenant_id is not None:
            payload["tenant_id"] = str(tenant_id)

        api_key_id = getattr(record, "api_key_id", None) or api_key_id_ctx.get()
        if api_key_id is not None:
            payload["api_key_id"] = str(api_key_id)

        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key.startswith("_") or key in payload:
                continue
            payload[key] = _sanitize_value(value)

        if record.exc_info:
            payload["exception"] = redact_secrets(
                self.formatException(record.exc_info)
            )

        return json.dumps(payload, default=str)


def configure_logging(log_level: str = "INFO") -> None:
    """Configure stdlib JSON logging to stdout for app and uvicorn loggers."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    request_id_filter = RequestIdFilter()
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(request_id_filter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(numeric_level)
    root_logger.addHandler(handler)

    for logger_name in ("llm_gateway", "uvicorn", "uvicorn.error", "uvicorn.access"):
        target = logging.getLogger(logger_name)
        target.handlers.clear()
        target.setLevel(numeric_level)
        target.propagate = True

    logging.getLogger("llm_gateway").addFilter(request_id_filter)

    access_logger = logging.getLogger("uvicorn.access")
    access_logger.filters.clear()
    access_logger.addFilter(_HealthAccessFilter(numeric_level))


class RequestIDMiddleware:
    """Pure ASGI middleware that binds X-Request-ID to contextvars and responses.

    WHY pure ASGI instead of BaseHTTPMiddleware:
    BaseHTTPMiddleware buffers responses in an extra task, which interferes with
    SSE streaming and disconnect handling. Pure ASGI keeps streaming zero-copy
    while guaranteeing X-Request-ID is echoed on every response, including errors.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_request_id: str | None = None
        for key, value in scope.get("headers", []):
            if key.lower() == b"x-request-id":
                raw_request_id = value.decode("latin-1")
                break

        request_id = resolve_request_id(raw_request_id)
        req_token = request_id_ctx.set(request_id)
        tenant_token = tenant_id_ctx.set(None)
        key_token = api_key_id_ctx.set(None)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            api_key_id_ctx.reset(key_token)
            tenant_id_ctx.reset(tenant_token)
            request_id_ctx.reset(req_token)
