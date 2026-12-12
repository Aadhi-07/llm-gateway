import hmac

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import settings


class GatewayAuthMiddleware:
    """Protect /v1/* endpoints with an optional shared Bearer key.

    WHY pure ASGI middleware:
    Checking the shared key before routing stops unauthorized requests before
    any provider call or body parsing, without buffering SSE streams.
    /health and / stay public for container healthchecks.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        if not path.startswith("/v1/") or settings.gateway_api_key is None:
            await self.app(scope, receive, send)
            return

        auth_header = ""
        for key, value in scope.get("headers", []):
            if key.lower() == b"authorization":
                auth_header = value.decode("latin-1")
                break

        scheme, _, token = auth_header.partition(" ")
        expected = settings.gateway_api_key.get_secret_value()
        is_valid = scheme.lower() == "bearer" and hmac.compare_digest(
            token.encode("utf-8"),
            expected.encode("utf-8"),
        )
        if not is_valid:
            response = JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Invalid or missing API key",
                        "type": "authentication_error",
                        "code": "invalid_api_key",
                    }
                },
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
