"""Deferred model calls through a provider's batch API (about half price, results within 24 h).

Used for work nobody waits for: the scheduled deep pass sends its verify calls
this way (dreaming/deferred.py). A backend that can batch has
`supports_batch = True` and two methods:

    submit_batch(requests) -> batch id       send the calls; returns at once
    batch_state(batch id)  -> BatchState     pending, or done with each call's result

A request is the keyword arguments of one `structured()` call (no tools: a
batch cannot run a tool loop). Results are keyed by the request's custom id;
each is an LLMResult, or an error message for a call that failed. Usage is
not added to the backend's usage log here: the caller records it when it
applies the results, inside its own call meter.

OpenAI implements it (Batch API on /v1/responses), and so does the offline
backend (runs the calls at once, for tests). The Claude backend does not
yet: with it, deep passes run directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from .base import LLMResult


@dataclass
class BatchRequest:
    custom_id: str
    call: dict  # keyword arguments of llm.structured: route, instructions, user_content, schema, effort, payload, model


@dataclass
class BatchState:
    status: Literal["pending", "done", "failed"]
    results: dict[str, LLMResult | str] = field(default_factory=dict)
    detail: str = ""  # provider status, or why it failed


class BatchLLM(Protocol):
    supports_batch: bool

    def submit_batch(self, requests: list[BatchRequest]) -> str: ...

    def batch_state(self, batch_id: str) -> BatchState: ...


def can_batch(llm: object) -> bool:
    return bool(getattr(llm, "supports_batch", False))
