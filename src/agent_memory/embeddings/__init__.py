"""Embeddings for vector search: interface, OpenAI and offline embedders, index."""

from __future__ import annotations

from ..config import Settings
from .base import Embedder, normalise, prepare, text_hash
from .index import VectorIndex
from .offline import HashEmbedder
from .openai_backend import OpenAIEmbedder


def make_embedder(settings: Settings) -> Embedder | None:
    kind = settings.resolved_embedder()
    if kind == "none":
        return None
    if kind == "offline":
        return HashEmbedder()
    if kind == "openai":
        return OpenAIEmbedder(settings.embedding_model, settings.embedding_dims)
    raise ValueError(f"unknown embedder {kind!r} (openai, offline or none)")


__all__ = ["Embedder", "HashEmbedder", "OpenAIEmbedder", "VectorIndex", "make_embedder", "normalise", "prepare", "text_hash"]
