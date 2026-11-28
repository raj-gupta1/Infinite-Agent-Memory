"""Hybrid retrieval (the R in RAG) over the memory layers.

A question searches three layers, each two ways (BM25 via FTS5, and cosine
similarity over text-embedding-3-small vectors; see embeddings.py):
  - notes  (distilled facts; each expands to the turns it cites)
  - pages  (wiki pages; give the whole picture of an entity)
  - turns  (raw transcripts; catch what dreaming did not extract)

The BM25 and vector rankings of each layer are fused with reciprocal rank
fusion (RRF). Turn candidates from direct search and from note expansion are
merged the same way, then cut to the evidence token budget. The
answer model always sees transcript turns, because those are what claims
must cite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .config import Settings, estimate_tokens
from .models import Note, Page, Turn
from .store import MemoryStore

if TYPE_CHECKING:
    from .embeddings import VectorIndex

RRF_K = 60


@dataclass
class Evidence:
    turns: list[Turn] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)

    @property
    def turn_ids(self) -> set[str]:
        return {t.id for t in self.turns}

    def merge(self, other: "Evidence") -> list[Turn]:
        """Add another search's results; return the turns that are new."""
        have = self.turn_ids
        new_turns = [t for t in other.turns if t.id not in have]
        self.turns.extend(new_turns)
        have_notes = {n.id for n in self.notes}
        self.notes.extend(n for n in other.notes if n.id not in have_notes)
        have_pages = {p.id for p in self.pages}
        self.pages.extend(p for p in other.pages if p.id not in have_pages)
        return new_turns


def rrf(*rankings: list[str]) -> dict[str, float]:
    """Reciprocal rank fusion: score = sum over rankings of 1 / (K + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (RRF_K + rank)
    return scores


class Retriever:
    """Hybrid retrieval. Each layer is searched with BM25 and (unless
    disabled) by vector similarity; the two rankings are fused with RRF."""

    def __init__(self, store: MemoryStore, settings: Settings, index: "VectorIndex | None" = None):
        self.store = store
        self.settings = settings
        mode = settings.retrieval
        if mode not in ("hybrid", "bm25", "vector"):
            raise ValueError(f"unknown retrieval mode {mode!r}")
        self.use_bm25 = mode in ("hybrid", "bm25")
        self.index = index if mode in ("hybrid", "vector") else None
        if mode == "vector" and self.index is None:
            raise ValueError("vector retrieval needs an embedder (AGENT_MEMORY_EMBEDDER)")

    def _rankings(self, user_id: str, query: str) -> dict[str, list[list[str]]]:
        s = self.settings
        out: dict[str, list[list[str]]] = {"note": [], "turn": [], "page": []}
        if self.use_bm25:
            out["note"].append([n.id for n, _ in self.store.search_notes(user_id, query, k=s.notes_k, include_inactive=True)])
            out["turn"].append([t.id for t, _ in self.store.search_turns(user_id, query, k=s.turns_k)])
            out["page"].append([p.id for p, _ in self.store.search_pages(user_id, query, k=s.pages_k)])
        if self.index is not None:
            self.index.sync(user_id)
            qvec = self.index.embed_query(query)
            for kind, k in (("note", s.notes_k), ("turn", s.turns_k), ("page", s.pages_k)):
                out[kind].append([item for item, _ in self.index.search(user_id, kind, qvec, k)])
        return out

    def search(self, user_id: str, query: str, *, budget_tokens: int | None = None,
               exclude_turn_ids: set[str] | None = None) -> Evidence:
        s = self.settings
        budget = budget_tokens if budget_tokens is not None else s.evidence_budget_tokens
        exclude = exclude_turn_ids or set()
        rankings = self._rankings(user_id, query)

        note_scores = rrf(*rankings["note"])
        note_ids = sorted(note_scores, key=lambda i: -note_scores[i])[: s.notes_k]
        notes = self.store.get_notes(note_ids)
        notes.sort(key=lambda n: n.status != "active")  # stable: active first, history after

        page_scores = rrf(*rankings["page"])
        page_ids = sorted(page_scores, key=lambda i: -page_scores[i])[: s.pages_k]
        pages_by_id = {p.id: p for p in self.store.pages_for_user(user_id)}
        pages = [pages_by_id[i] for i in page_ids if i in pages_by_id]

        scores = rrf(*rankings["turn"])
        for rank, note in enumerate(notes):
            weight = 1.0 if note.status == "active" else 0.5
            for tid in note.source_turn_ids:
                scores[tid] = scores.get(tid, 0.0) + weight / (RRF_K + rank)
        ranked = sorted((tid for tid in scores if tid not in exclude), key=lambda tid: -scores[tid])

        turns_by_id = {t.id: t for t in self.store.get_turns(ranked)}
        used = sum(estimate_tokens(n.text) + 12 for n in notes) + sum(estimate_tokens(p.body) for p in pages)
        chosen: list[Turn] = []
        for tid in ranked:
            turn = turns_by_id.get(tid)
            if turn is None:
                continue
            cost = estimate_tokens(turn.content) + 16
            if used + cost > budget and chosen:
                continue  # skip turns that do not fit; a shorter one later may
            chosen.append(turn)
            used += cost
        if notes:
            self.store.touch_notes(n.id for n in notes)
        return Evidence(turns=chosen, notes=notes, pages=pages)


def turn_date(store: MemoryStore, turn: Turn, cache: dict[str, str | None]) -> str | None:
    if turn.ts:
        return turn.ts
    if turn.session_id not in cache:
        session = store.get_session(turn.session_id)
        cache[turn.session_id] = session.started_at if session else None
    return cache[turn.session_id]


def format_evidence(store: MemoryStore, evidence: Evidence) -> str:
    """Render evidence for the answer model: notes, pages, then turns in time order."""
    dates: dict[str, str | None] = {}
    parts: list[str] = []
    if evidence.notes:
        lines = []
        for n in evidence.notes:
            state = "" if n.status == "active" else f"; {n.status}" + (f" until {n.valid_to}" if n.valid_to else "")
            when = f"; event {n.event_date}" if n.event_date else ""
            lines.append(f"[{n.id}] {n.entity}: {n.text} (sources: {', '.join(n.source_turn_ids)}{when}{state})")
        parts.append("Memory notes:\n" + "\n".join(lines))
    if evidence.pages:
        parts.append("Memory pages:\n" + "\n\n".join(f"## {p.title}\n{p.body}" for p in evidence.pages))
    if evidence.turns:
        ordered = sorted(evidence.turns, key=lambda t: (turn_date(store, t, dates) or "", t.session_id, t.idx))
        lines = [f"[{t.id}] ({turn_date(store, t, dates) or 'date unknown'}) {t.role}: {t.content}" for t in ordered]
        parts.append("Transcript turns (cite these ids):\n" + "\n".join(lines))
    return "\n\n".join(parts) if parts else "(no matching memory)"
