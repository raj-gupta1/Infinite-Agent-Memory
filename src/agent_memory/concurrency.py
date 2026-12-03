"""Run independent, I/O-bound work (model and embedding calls) in parallel."""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def parallel_map(fn: Callable[[T], R], items: Iterable[T], workers: int) -> list[R]:
    """Like map(), but runs up to `workers` calls at once. Results keep input
    order. With workers <= 1 it runs inline, which keeps tests deterministic."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    # Each task runs in its own copy of the caller's context, so open call meters
    # (meter.py) see the requests made in worker threads.
    contexts = [contextvars.copy_context() for _ in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(lambda ctx, item: ctx.run(fn, item), contexts, items))
