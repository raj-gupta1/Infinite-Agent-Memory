"""Paired significance tests for two systems graded on the same questions."""

from __future__ import annotations

import math
import random


def bootstrap_diff(a: list[bool], b: list[bool], *, resamples: int = 10_000, seed: int = 0) -> dict:
    """Paired bootstrap of accuracy(a) - accuracy(b): mean and 95% interval."""
    n = len(a)
    if n == 0 or n != len(b):
        return {"diff": None, "low": None, "high": None}
    rng = random.Random(seed)
    pairs = [(int(x), int(y)) for x, y in zip(a, b)]
    diffs = []
    for _ in range(resamples):
        total = 0
        for _ in range(n):
            x, y = pairs[rng.randrange(n)]
            total += x - y
        diffs.append(total / n)
    diffs.sort()
    return {"diff": round(sum(x - y for x, y in pairs) / n, 4), "low": round(diffs[int(0.025 * resamples)], 4),
            "high": round(diffs[int(0.975 * resamples) - 1], 4)}


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test (two-sided binomial on the discordant pairs)."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p": 1.0}
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"only_a": only_a, "only_b": only_b, "p": round(min(1.0, 2 * tail), 4)}
