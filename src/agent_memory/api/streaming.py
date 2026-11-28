"""Server-sent events: run a traced use case and stream its pipeline live.

The work runs on its own thread with its own MemorySystem (SQLite
connections are per thread). Each trace event is sent as it happens:

    event: step    data: {"step": "fusion", "title": "...", "at_ms": 12.3, "data": {...}}
    ...
    event: done    data: <the same body the non-streaming endpoint returns>
or  event: error   data: {"title": "...", "detail": "..."}

Browsers read it with fetch() and a stream reader (EventSource cannot POST).
If the client goes away, the work still finishes and is saved: like the
non-streaming call, a message is logged and answered either way.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable, Iterator

from fastapi.responses import StreamingResponse

from ..app import MemorySystem
from ..llm import LLMError, RefusalError
from ..storage import ConflictError
from ..tracing import Trace
from .runtime import Runtime

Work = Callable[[MemorySystem, Trace], dict]

SSE_RESPONSES = {200: {"description": "A `text/event-stream` of `step` events, then one `done` (or `error`) event.",
                       "content": {"text/event-stream": {"schema": {"type": "string"}}}}}


def frame(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _problem(exc: Exception) -> dict:
    if isinstance(exc, RefusalError):
        return {"title": "The model declined the request", "status": 502, "detail": str(exc)}
    if isinstance(exc, LLMError):
        return {"title": "Model call failed", "status": 502, "detail": str(exc)}
    if isinstance(exc, ConflictError):
        return {"title": "Conflict", "status": 409, "detail": str(exc)}
    if isinstance(exc, ValueError):
        return {"title": "Bad request", "status": 400, "detail": str(exc)}
    return {"title": "Internal error", "status": 500, "detail": type(exc).__name__}


def stream(runtime: Runtime, work: Work) -> StreamingResponse:
    events: queue.Queue = queue.Queue()

    def run() -> None:
        trace = Trace(sink=lambda event: events.put(("step", event)))
        try:
            with runtime.system() as system:
                events.put(("done", work(system, trace)))
        except Exception as exc:  # reported to the client as an error event
            events.put(("error", _problem(exc)))
        finally:
            events.put(None)

    threading.Thread(target=run, name="memory-stream", daemon=True).start()

    def body() -> Iterator[str]:
        while True:
            item = events.get()
            if item is None:
                return
            yield frame(*item)

    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
