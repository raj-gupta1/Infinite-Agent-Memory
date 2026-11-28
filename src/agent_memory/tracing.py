"""Pipeline tracing: what each step of answering (or dreaming) did, as it happens.

Components take an optional Trace and emit events into it: the compaction
decision, each retrieval signal's ranking and the fused evidence, the prompt
blocks, tool calls, the model's raw segments, each provenance verdict. The
events are stored with the answer (so any past answer's pipeline can be
replayed) and can be streamed live through a sink (the web UI's
server-sent events).

Tracing never changes behaviour: with no trace, components do the same work.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

Sink = Callable[[dict], None]


class Trace:
    def __init__(self, sink: Sink | None = None):
        self.sink = sink
        self.events: list[dict] = []
        self._t0 = time.perf_counter()

    def emit(self, step: str, title: str, **data: Any) -> dict:
        event = {"step": step, "title": title, "at_ms": round((time.perf_counter() - self._t0) * 1000, 1), "data": data}
        self.events.append(event)
        if self.sink is not None:
            try:
                self.sink(event)
            except Exception:  # a broken listener must never break the pipeline
                self.sink = None
        return event

    @contextmanager
    def span(self, step: str, title: str, **data: Any) -> Iterator[dict]:
        """Time a step; the caller fills `out` with results before it is emitted."""
        started = time.perf_counter()
        out: dict = dict(data)
        yield out
        out["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self.emit(step, title, **out)


class NullTrace(Trace):
    """The default: records nothing, costs nothing."""

    def emit(self, step: str, title: str, **data: Any) -> dict:
        return {}

    @contextmanager
    def span(self, step: str, title: str, **data: Any) -> Iterator[dict]:
        yield {}


NULL = NullTrace()
