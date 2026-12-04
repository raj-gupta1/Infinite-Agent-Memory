"""Per-user vector index over turns, notes and pages, stored in SQLite.

- Vectors live in the same file as the rest of memory (single-file
  persistence). They are cached by (model, content hash), so identical text
  is embedded once across users and runs.
- sync() embeds only new or changed items, in one batched pass.
- Search is exact cosine similarity in numpy: milliseconds at per-user memory
  sizes, deterministic, and no separate vector service to run.
"""

from __future__ import annotations

import numpy as np

from ..storage import MemoryStore
from .base import Embedder, prepare, text_hash


class VectorIndex:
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
            return [(t.id, f"{t.role}: {t.content}") for t in self.store.transcripts.all_for_user(user_id)]
        if kind == "note":
            return [(n.id, f"{n.entity}: {n.text}") for n in self.store.notes.for_user(user_id, status=None)]
        return [(p.id, f"{p.title}\n{p.body}") for p in self.store.pages.for_user(user_id)]

    def sync(self, user_id: str) -> dict[str, int]:
        """Embed whatever is new or changed for this user, in one batched pass
        across turns, notes and pages. Returns counts per kind."""
        pending: dict[str, list[tuple[str, str, str]]] = {}
        for kind in self.KINDS:
            indexed = self.store.vectors.indexed(user_id, kind, self.model)
            todo = []
            for item_id, raw in self._items(user_id, kind):
                text = prepare(raw)
                digest = text_hash(text)
                if indexed.get(item_id) != digest:
                    todo.append((item_id, text, digest))
            if todo:
                pending[kind] = todo
        if not pending:
            return {}
        self._ensure_vectors({h: t for todo in pending.values() for _, t, h in todo})
        with self.store.transaction():
            for kind, todo in pending.items():
                self.store.vectors.put_index(kind, self.model, [(i, user_id, h) for i, _, h in todo])
        for kind in pending:
            self._matrices.pop((user_id, kind), None)
        return {kind: len(todo) for kind, todo in pending.items()}

    def _ensure_vectors(self, by_hash: dict[str, str]) -> None:
        have = self.store.vectors.cached(self.model, by_hash)
        missing = [h for h in by_hash if h not in have]
        if not missing:
            return
        vectors = self.embedder.embed([by_hash[h] for h in missing])
        with self.store.transaction():
            self.store.vectors.put(self.model, [(h, len(v), v.astype(np.float32).tobytes()) for h, v in zip(missing, vectors)])

    def forget_cache(self, user_id: str) -> None:
        """Drop in-memory matrices after rows were deleted underneath them."""
        for key in [k for k in self._matrices if k[0] == user_id]:
            del self._matrices[key]

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Vectors for any texts, in one batched request for those not cached yet."""
        prepared = [prepare(t) for t in texts]
        digests = [text_hash(t) for t in prepared]
        self._ensure_vectors(dict(zip(digests, prepared)))
        cached = self.store.vectors.cached(self.model, digests)
        return [np.frombuffer(cached[d], dtype=np.float32) for d in digests]

    def embed_query(self, text: str) -> np.ndarray:
        text = prepare(text)
        digest = text_hash(text)
        self._ensure_vectors({digest: text})
        return np.frombuffer(self.store.vectors.cached(self.model, [digest])[digest], dtype=np.float32)

    def search(self, user_id: str, kind: str, query: np.ndarray, k: int, min_score: float = 0.0) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        key = (user_id, kind)
        if key not in self._matrices:
            rows = self.store.vectors.for_user(user_id, kind, self.model)
            ids = [r[0] for r in rows]
            matrix = (np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows
                      else np.zeros((0, len(query)), np.float32))
            self._matrices[key] = (ids, matrix)
        ids, matrix = self._matrices[key]
        if not ids:
            return []
        scores = matrix @ query
        k = min(k, len(ids))
        top = np.argpartition(-scores, k - 1)[:k]  # O(n) selection, then sort only the top k
        top = top[np.argsort(-scores[top])]
        # A score of 0 or below means no relation at all; never return those. Below
        # `min_score` (the relevance floor) a hit is too weak to be worth the prompt.
        return [(ids[i], float(scores[i])) for i in top if scores[i] > 0 and scores[i] >= min_score]
