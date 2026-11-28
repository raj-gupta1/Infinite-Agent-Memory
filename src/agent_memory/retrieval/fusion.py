"""Reciprocal rank fusion: combine rankings without calibrating their scores."""

from __future__ import annotations

RRF_K = 60


def rrf(*rankings: list[str]) -> dict[str, float]:
    """score(item) = sum over rankings of 1 / (K + rank). Items ranked high by
    several retrievers rise; BM25 and cosine scores never need to be compared."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (RRF_K + rank)
    return scores
