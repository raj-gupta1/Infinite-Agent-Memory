"""Model access: one interface (base.LLM), three backends."""

from __future__ import annotations

from ..config import Settings
from .anthropic_backend import FALLBACK_BETA, AnthropicLLM
from .base import LLM, LLMError, LLMResult, RefusalError, ToolHandler, UsageLog
from .batch import BatchRequest, BatchState, can_batch
from .offline import OfflineLLM, offline_route
from .openai_backend import OpenAILLM, to_openai_tool


def make_llm(settings: Settings) -> LLM:
    """Build the backend named by settings.llm. SDK clients are created
    lazily inside each backend, so offline use needs no provider package."""
    if settings.llm == "openai":
        return OpenAILLM(settings)
    if settings.llm == "anthropic":
        return AnthropicLLM(settings)
    if settings.llm == "offline":
        return OfflineLLM()
    raise ValueError(f"unknown llm backend {settings.llm!r} (openai, anthropic or offline)")


__all__ = ["BatchRequest", "BatchState", "can_batch", "LLM", "LLMError", "LLMResult", "RefusalError", "ToolHandler", "UsageLog", "make_llm",
           "OpenAILLM", "AnthropicLLM", "OfflineLLM", "offline_route", "to_openai_tool", "FALLBACK_BETA"]
