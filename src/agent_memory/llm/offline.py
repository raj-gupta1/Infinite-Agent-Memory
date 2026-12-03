"""Deterministic offline stand-in for the model.

It lets the tests, the demo and the CLI run end to end without an API key.
It is NOT a memory baseline and is never used in reported evaluation
numbers: each route below implements a crude, rule-based version of the
real prompt's job, driven by the structured `payload` the caller passes
alongside the prompt (the Claude backend ignores `payload`).
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable

from .base import LLMError, LLMResult, ToolHandler, UsageLog
from .batch import BatchRequest, BatchState

Handler = Callable[[dict], dict]
_HANDLERS: dict[str, Handler] = {}


def offline_route(name: str) -> Callable[[Handler], Handler]:
    """Register the offline behaviour for one route."""

    def register(fn: Handler) -> Handler:
        _HANDLERS[name] = fn
        return fn

    return register


# Offline "batches" finish at once and live in this process only; a batch id this
# process does not know (after a restart) is reported as failed, so its notes are
# simply checked again by a later deep pass.
_BATCHES: dict[str, dict[str, LLMResult | str]] = {}
_BATCHES_LOCK = threading.Lock()


class OfflineLLM:
    supports_batch = True

    def __init__(self) -> None:
        self.usage_log = UsageLog()

    def submit_batch(self, requests: list[BatchRequest]) -> str:
        from . import offline_routes  # noqa: F401

        results: dict[str, LLMResult | str] = {}
        for r in requests:
            handler = _HANDLERS.get(r.call["route"])
            results[r.custom_id] = (f"offline model has no behaviour for route {r.call['route']!r}" if handler is None else
                                    LLMResult(data=handler(r.call.get("payload") or {}), usage={},
                                              model="offline-stub (batch)", stop_reason="end_turn"))
        batch_id = f"batch_offline_{uuid.uuid4().hex[:12]}"
        with _BATCHES_LOCK:
            _BATCHES[batch_id] = results
        return batch_id

    def batch_state(self, batch_id: str) -> BatchState:
        with _BATCHES_LOCK:
            results = _BATCHES.get(batch_id)
        if results is None:
            return BatchState("failed", detail="unknown offline batch (the process restarted)")
        return BatchState("done", dict(results), detail="completed")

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
