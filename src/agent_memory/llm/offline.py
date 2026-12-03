"""Deterministic offline stand-in for the model.

It lets the tests, the demo and the CLI run end to end without an API key.
It is NOT a memory baseline and is never used in reported evaluation
numbers: each route below implements a crude, rule-based version of the
real prompt's job, driven by the structured `payload` the caller passes
alongside the prompt (the Claude backend ignores `payload`).
"""

from __future__ import annotations

from collections.abc import Callable

from .base import LLMError, LLMResult, ToolHandler, UsageLog

Handler = Callable[[dict], dict]
_HANDLERS: dict[str, Handler] = {}


def offline_route(name: str) -> Callable[[Handler], Handler]:
    """Register the offline behaviour for one route."""

    def register(fn: Handler) -> Handler:
        _HANDLERS[name] = fn
        return fn

    return register


class OfflineLLM:
    def __init__(self) -> None:
        self.usage_log = UsageLog()

    def structured(
        self,
        *,
        route: str,
        instructions: str,
        user_content: str,
        schema: dict,
        effort: str,
        injected: str | None = None,
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
        tool_handler: ToolHandler | None = None,
        max_tool_rounds: int = 0,
        payload: dict | None = None,
        model: str | None = None,
    ) -> LLMResult:
        # Import the modules that register routes, lazily, to avoid cycles.
        from . import offline_routes  # noqa: F401

        handler = _HANDLERS.get(route)
        if handler is None:
            raise LLMError(f"offline model has no behaviour for route {route!r}")
        data = handler(payload or {})
        self.usage_log.add(route, {"input_tokens": 0, "output_tokens": 0}, model="offline-stub")  # one simulated request
        return LLMResult(data=data, usage={}, model="offline-stub", stop_reason="end_turn")
