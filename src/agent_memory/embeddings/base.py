"""The embedder interface and helpers shared by every embedder."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

MAX_CHARS = 24_000  # text-embedding-3 accepts 8191 tokens; ~3 chars/token leaves headroom


class Embedder(Protocol):
    model: str  # cache key: never mix vectors from different models or dimensions
    usage: dict

    def embed(self, texts: list[str]) -> list[np.ndarray]: ...


def normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def prepare(text: str) -> str:
    """The API rejects empty input and caps length; apply both rules up front."""
    return (text.strip() or "(empty)")[:MAX_CHARS]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
