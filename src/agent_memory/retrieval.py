"""Hybrid retrieval over the memory layers.

A question searches three indexes (BM25 via FTS5):
  - notes  (distilled facts; each expands to the turns it cites)
  - pages  (wiki pages; give the whole picture of an entity)
  - turns  (raw transcripts; catch what dreaming did not extract)

Turn candidates from the direct search and from note expansion are merged
with reciprocal rank fusion, then cut to the evidence token budget. The
answer model always sees transcript turns, because those are what claims
must cite.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings, estimate_tokens
from .models import Note, Page, Turn
from .store import MemoryStore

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


class Retriever:
    def __init__(self, store: MemoryStore, settings: Settings):
        self.store = store
        self.settings = settings

    def search(self, user_id: str, query: str, *, budget_tokens: int | None = None,
               exclude_turn_ids: set[str] | None = None) -> Evidence:
        s = self.settings
        budget = budget_tokens if budget_tokens is not None else s.evidence_budget_tokens
        exclude = exclude_turn_ids or set()

        notes = [n for n, _ in self.store.search_notes(user_id, query, k=s.notes_k, include_inactive=True)]
        notes.sort(key=lambda n: n.status != "active")  # stable: active first, history after
        pages = [p for p, _ in self.store.search_pages(user_id, query, k=s.pages_k)]
        direct = [t for t, _ in self.store.search_turns(user_id, query, k=s.turns_k)]

        scores: dict[str, float] = {}
        for rank, turn in enumerate(direct):
            scores[turn.id] = scores.get(turn.id, 0.0) + 1.0 / (RRF_K + rank)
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
