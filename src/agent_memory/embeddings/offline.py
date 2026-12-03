"""Offline stand-in: a hashed bag of content words. Purely lexical (no
semantics), deterministic, no network. For tests and key-less demos only."""

from __future__ import annotations

import hashlib

import numpy as np

from ..text import content_words
from ..meter import record_embedding
from .base import normalise


class HashEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim
        self.model = f"offline-hash-{dim}"
        self.usage = {"calls": 0, "texts": 0, "input_tokens": 0}

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        self.usage["calls"] += 1
        self.usage["texts"] += len(texts)
        record_embedding(requests=1, texts=len(texts), input_tokens=0)
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for word in content_words(text):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
            out.append(normalise(vec))
        return out
