"""Call meter: every model and embedding request made for one piece of work.

An answer, or a dreaming run, opens a meter with `metered()`. While it is
open, each chat-model call and embedding request made on its behalf is
recorded in it: by the LLM backends through `UsageLog.add`, and by the
embedding backends through `record_embedding`. `parallel_map` copies the
caller's context into its worker threads, so parallel steps are counted too.

It counts API requests, not steps: an answer that searches memory twice is
one `answer` step but three requests, because each tool round is a request
that resends the prompt. That is what the bill counts.

Meters nest (a dreaming run inside a request both see a call), and a call
made with no meter open is simply not recorded here (`UsageLog` still sums
it per route).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE: ContextVar[tuple[CallMeter, ...]] = ContextVar("agent_memory_meters", default=())

_TOKEN_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens", "reasoning_tokens")


class CallMeter:
    """Requests and tokens for one answer or one dreaming run (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: list[dict] = []  # one entry per model step, in the order they finished
        self.embedding = {"requests": 0, "texts": 0, "input_tokens": 0}

    def add_model_call(self, route: str, usage: dict, *, requests: int, model: str) -> None:
        entry = {"route": route, "model": model, "requests": requests}
        entry.update({k: int(usage.get(k, 0) or 0) for k in _TOKEN_KEYS})
        with self._lock:
            self.calls.append(entry)

    def add_embedding(self, *, requests: int, texts: int, input_tokens: int) -> None:
        with self._lock:
            self.embedding["requests"] += requests
            self.embedding["texts"] += texts
            self.embedding["input_tokens"] += input_tokens

    def summary(self) -> dict:
        """Totals plus the per-step list. `requests` is what was billed as chat-model requests;
        `input_tokens` is the whole prompt (uncached + cached + cache writes)."""
        with self._lock:
            calls = [dict(c) for c in self.calls]
            embedding = dict(self.embedding)
        uncached = sum(c["input_tokens"] for c in calls)
        cached = sum(c["cache_read_input_tokens"] for c in calls)
        written = sum(c["cache_creation_input_tokens"] for c in calls)
        return {
            "requests": sum(c["requests"] for c in calls),
            "steps": len(calls),
            "input_tokens": uncached + cached + written,
            "cached_input_tokens": cached,
            "output_tokens": sum(c["output_tokens"] for c in calls),
            "reasoning_tokens": sum(c["reasoning_tokens"] for c in calls),
            "embedding_requests": embedding["requests"],
            "embedding_tokens": embedding["input_tokens"],
            "calls": calls,
        }


@contextmanager
def metered(meter: CallMeter | None = None) -> Iterator[CallMeter]:
    """Record every request made inside the block (and in threads started with its context)."""
    meter = meter if meter is not None else CallMeter()
    if any(m is meter for m in _ACTIVE.get()):  # already open here: don't count its calls twice
        yield meter
        return
    token = _ACTIVE.set((*_ACTIVE.get(), meter))
    try:
        yield meter
    finally:
        _ACTIVE.reset(token)


def record_model_call(route: str, usage: dict, *, requests: int, model: str) -> None:
    for meter in _ACTIVE.get():
        meter.add_model_call(route, usage, requests=requests, model=model)


def record_embedding(*, requests: int, texts: int, input_tokens: int) -> None:
    for meter in _ACTIVE.get():
        meter.add_embedding(requests=requests, texts=texts, input_tokens=input_tokens)
