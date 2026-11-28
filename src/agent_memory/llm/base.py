"""The model interface every backend implements, and shared result types.

Callers ask for one thing: `structured(route=..., ...)` returns JSON that
matches the route's schema. Prompt layout is the same for every backend,
ordered for prefix caching:

    1. route instructions  (frozen text, identical for every call on the route)
    2. injected context    (per user; changes only when dreaming runs)
    3. session history, then the volatile message (evidence + question)
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

ToolHandler = Callable[[str, dict], str]


class LLMError(RuntimeError):
    """The model call did not produce a usable structured result."""


class RefusalError(LLMError):
    """The model declined the request."""


@dataclass
class LLMResult:
    data: dict
    usage: dict
    model: str
    stop_reason: str
    tool_calls: list[dict] = field(default_factory=list)


class UsageLog:
    """Token usage summed per route (thread-safe: steps call models in parallel)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_route: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def add(self, route: str, usage: dict) -> None:
        with self._lock:
            bucket = self.by_route[route]
            bucket["calls"] += 1
            for key, value in usage.items():
                if isinstance(value, int):
                    bucket[key] += value

    def as_dict(self) -> dict:
        with self._lock:
            return {route: dict(values) for route, values in self.by_route.items()}


class LLM(Protocol):
    usage_log: UsageLog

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
    ) -> LLMResult: ...
