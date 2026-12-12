import httpx

from app.config import Settings
from app.providers.base import Provider
from app.providers.gemini_provider import GeminiProvider
from app.providers.ollama import OllamaProvider


def build_provider_registry(
    client: httpx.AsyncClient,
    settings: Settings,
) -> dict[str, Provider]:
    """Build the provider name -> instance mapping at app startup.

    WHY a registry dict:
    Centralizing provider construction in one dict means adding another
    backend only requires implementing Provider and adding one entry here,
    while every provider shares the single lifespan-managed AsyncClient.
    """
    return {
        "gemini": GeminiProvider(
            client=client,
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
            default_model=settings.default_model,
            name="gemini",
        ),
        "ollama": OllamaProvider(
            client=client,
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout=httpx.Timeout(
                timeout=settings.ollama_request_timeout_read,
                connect=settings.request_timeout_connect,
            ),
        ),
    }
