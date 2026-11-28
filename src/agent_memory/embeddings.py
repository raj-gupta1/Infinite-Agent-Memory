"""Vector search: embedders and a per-user vector index stored in SQLite.

- Embeddings come from OpenAI `text-embedding-3-small` by default.
- Vectors live in the same SQLite file as the rest of memory (vector_cache),
  so persistence stays a single file. They are cached by (model, content
  hash): identical text is embedded once, across users and runs.
- Search is exact cosine similarity in numpy. Per-user memory is small
  enough (hundreds to tens of thousands of items) that a brute-force scan
  takes milliseconds, and exact search keeps evaluation deterministic.

The index is synced lazily before each search: new turns, notes and pages
(or notes whose text changed) are embedded, everything else is reused.
"""

from __future__ import annotations

import hashlib
from typing import Any, Protocol

import numpy as np

from .config import Settings
from .staging import content_words
from .store import MemoryStore

MAX_CHARS = 24_000  # text-embedding-3 accepts 8191 tokens; ~3 chars/token leaves headroom
BATCH_ITEMS = 128
BATCH_CHARS = 200_000


class Embedder(Protocol):
    model: str
    usage: dict

    def embed(self, texts: list[str]) -> list[np.ndarray]: ...


def _normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _prepare(text: str) -> str:
    text = text.strip() or "(empty)"
    return text[:MAX_CHARS]


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", dimensions: int = 0, client: Any | None = None):
        if client is None:
            import openai

            client = openai.OpenAI(max_retries=4)  # reads OPENAI_API_KEY
        self.client = client
        self.dimensions = dimensions
        # The cache key includes the dimension so a change never mixes vectors.
        self.model = model if not dimensions else f"{model}@{dimensions}"
        self._api_model = model
        self.usage = {"calls": 0, "texts": 0, "input_tokens": 0}

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        batch: list[str] = []
        size = 0
        for text in (_prepare(t) for t in texts):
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
        self.usage["input_tokens"] += int(getattr(response.usage, "prompt_tokens", 0) or 0)
        ordered = sorted(response.data, key=lambda d: d.index)
        return [_normalise(np.array(d.embedding, dtype=np.float32)) for d in ordered]


class HashEmbedder:
    """Offline stand-in: a hashed bag of content words. Purely lexical (no
    semantics), deterministic, no network. For tests and key-less demos only."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.model = f"offline-hash-{dim}"
        self.usage = {"calls": 0, "texts": 0, "input_tokens": 0}

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        self.usage["calls"] += 1
        self.usage["texts"] += len(texts)
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for word in content_words(text):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
            out.append(_normalise(vec))
        return out


def make_embedder(settings: Settings) -> Embedder | None:
    kind = settings.resolved_embedder()
    if kind == "none":
        return None
    if kind == "offline":
        return HashEmbedder()
    if kind == "openai":
        return OpenAIEmbedder(settings.embedding_model, settings.embedding_dims)
    raise ValueError(f"unknown embedder {kind!r} (openai, offline or none)")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class VectorIndex:
    """Embeds a user's turns, notes and pages and searches them by cosine similarity."""

    KINDS = ("turn", "note", "page")

    def __init__(self, store: MemoryStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder
        self._matrices: dict[tuple[str, str], tuple[list[str], np.ndarray]] = {}

    @property
    def model(self) -> str:
        return self.embedder.model

    def _items(self, user_id: str, kind: str) -> list[tuple[str, str]]:
        if kind == "turn":
            return [(t.id, f"{t.role}: {t.content}") for t in self.store.all_turns(user_id)]
        if kind == "note":
            return [(n.id, f"{n.entity}: {n.text}") for n in self.store.notes_for_user(user_id, status=None)]
        return [(p.id, f"{p.title}\n{p.body}") for p in self.store.pages_for_user(user_id)]

    def sync(self, user_id: str) -> dict[str, int]:
        """Embed whatever is new or changed for this user, in one batched pass
        across turns, notes and pages. Returns counts per kind."""
        pending: dict[str, list[tuple[str, str, str]]] = {}
        for kind in self.KINDS:
            items = [(item_id, _prepare(text)) for item_id, text in self._items(user_id, kind)]
            indexed = self.store.indexed_items(user_id, kind, self.model)
            todo = [(i, t, text_hash(t)) for i, t in items if indexed.get(i) != text_hash(t)]
            if todo:
                pending[kind] = todo
        if not pending:
            return {}
        self._ensure_vectors({h: t for todo in pending.values() for _, t, h in todo})
        with self.store.transaction():
            for kind, todo in pending.items():
                self.store.put_index(kind, self.model, [(i, user_id, h) for i, _, h in todo])
        for kind in pending:
            self._matrices.pop((user_id, kind), None)
        return {kind: len(todo) for kind, todo in pending.items()}

    def _ensure_vectors(self, by_hash: dict[str, str]) -> None:
        have = self.store.cached_vectors(self.model, by_hash)
        missing = [h for h in by_hash if h not in have]
        if not missing:
            return
        vectors = self.embedder.embed([by_hash[h] for h in missing])
        with self.store.transaction():
            self.store.put_vectors(self.model, [(h, len(v), v.astype(np.float32).tobytes()) for h, v in zip(missing, vectors)])

    def embed_query(self, text: str) -> np.ndarray:
        text = _prepare(text)
        h = text_hash(text)
        self._ensure_vectors({h: text})
        return np.frombuffer(self.store.cached_vectors(self.model, [h])[h], dtype=np.float32)

    def search(self, user_id: str, kind: str, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        key = (user_id, kind)
        if key not in self._matrices:
            rows = self.store.user_vectors(user_id, kind, self.model)
            ids = [r[0] for r in rows]
            matrix = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else np.zeros((0, len(query)), np.float32)
            self._matrices[key] = (ids, matrix)
        ids, matrix = self._matrices[key]
        if not ids:
            return []
        scores = matrix @ query
        top = np.argsort(-scores)[:k]
        # A score of 0 or below means no relation at all; never return those.
        return [(ids[i], float(scores[i])) for i in top if scores[i] > 0]
