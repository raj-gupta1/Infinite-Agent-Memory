"""OpenAI embeddings (text-embedding-3-small by default), batched."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..meter import record_embedding
from .base import normalise, prepare

BATCH_ITEMS = 128
BATCH_CHARS = 200_000


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", dimensions: int = 0, client: Any | None = None):
        if client is None:
            import openai

            client = openai.OpenAI(max_retries=4)  # reads OPENAI_API_KEY
        self.client = client
        self.dimensions = dimensions
        self._api_model = model
        self.model = model if not dimensions else f"{model}@{dimensions}"
        self.usage = {"calls": 0, "texts": 0, "input_tokens": 0}

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        batch: list[str] = []
        size = 0
        for text in (prepare(t) for t in texts):
            if batch and (len(batch) >= BATCH_ITEMS or size + len(text) > BATCH_CHARS):
                out += self._call(batch)
                batch, size = [], 0
            batch.append(text)
            size += len(text)
        if batch:
            out += self._call(batch)
        return out

    def _call(self, batch: list[str]) -> list[np.ndarray]:
        kwargs: dict[str, Any] = {"model": self._api_model, "input": batch}
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions
        response = self.client.embeddings.create(**kwargs)
        self.usage["calls"] += 1
        self.usage["texts"] += len(batch)
        tokens = int(getattr(response.usage, "prompt_tokens", 0) or 0)
        self.usage["input_tokens"] += tokens
        record_embedding(requests=1, texts=len(batch), input_tokens=tokens)
        return [normalise(np.array(d.embedding, dtype=np.float32)) for d in sorted(response.data, key=lambda d: d.index)]
