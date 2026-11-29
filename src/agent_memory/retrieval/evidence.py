"""What retrieval hands to the answer model, and how it is rendered."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..domain import Note, Page, Relation, Turn
from ..storage import MemoryStore


@dataclass
class Evidence:
    turns: list[Turn] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)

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
        have_rel = {r.id for r in self.relations}
        self.relations.extend(r for r in other.relations if r.id not in have_rel)
        return new_turns


def turn_date(store: MemoryStore, turn: Turn, cache: dict[str, str | None]) -> str | None:
    if turn.ts:
        return turn.ts
    if turn.session_id not in cache:
        session = store.transcripts.get_session(turn.session_id)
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
            if n.conflicts_with:
                state += f"; CONFLICTS with {', '.join(n.conflicts_with)}"
            lines.append(f"[{n.id}] {n.entity}: {n.text} (sources: {', '.join(n.source_turn_ids)}{when}{state})")
        parts.append("Memory notes:\n" + "\n".join(lines))
    if evidence.relations:
        lines = [f"[{r.id}] {r.render()} (sources: {', '.join(r.source_turn_ids)})" for r in evidence.relations]
        parts.append("Memory graph (links between people, places and things):\n" + "\n".join(lines))
    if evidence.pages:
        parts.append("Memory pages:\n" + "\n\n".join(f"## {p.title}\n{p.body}" for p in evidence.pages))
    if evidence.turns:
        ordered = sorted(evidence.turns, key=lambda t: (turn_date(store, t, dates) or "", t.session_id, t.idx))
        lines = [f"[{t.id}] ({turn_date(store, t, dates) or 'date unknown'}) {t.role}: {t.content}" for t in ordered]
        parts.append("Transcript turns (cite these ids):\n" + "\n".join(lines))
    return "\n\n".join(parts) if parts else "(no matching memory)"
