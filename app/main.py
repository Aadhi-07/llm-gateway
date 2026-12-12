import time
import uuid

from fastapi import FastAPI

from app.config import settings
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
    HealthResponse,
)

# WHY FastAPI:
# FastAPI is async-first (built on Starlette/ASGI) and uses Pydantic v2
# natively, which makes it ideal for I/O-bound LLM proxying with low RAM usage.
app = FastAPI(title=settings.app_name, version="0.1.0")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness check used by Docker, Caddy, and load balancers."""
    return HealthResponse(status="ok", service=settings.app_name)


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
    """OpenAI-compatible chat completions endpoint (Stage 1 Step 1 mock).

    WHY start with a mock response:
    Verifying the HTTP contract, routing, and schemas first lets us test
    the full request/response cycle and Docker build before adding external
    network calls.
    """
    last_user_message = request.messages[-1].content
    reply_text = f"[mock] Echo from {request.model}: {last_user_message}"

    # Simple approximate token counts for the mock response.
    prompt_tokens = sum(len(m.content.split()) for m in request.messages)
    completion_tokens = len(reply_text.split())

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        object="chat.completion",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=reply_text),
                finish_reason="stop",
            )
        ],
        usage=ChatUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
