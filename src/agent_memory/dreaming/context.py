"""Shared state for one dreaming run, and how its inputs are rendered."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from ..config import Settings
from ..domain import Note, Turn
from ..llm import LLM
from ..storage import MemoryStore


@dataclass
class DreamStats:
    run_id: str
    kind: str
    sessions: int = 0
    added: int = 0
    superseded: int = 0
    confirmed: int = 0
    retracted: int = 0
    relations: int = 0
    checked: int = 0
    verified: int = 0
    corrected: int = 0
    unsupported: int = 0
    pages: int = 0
    skills_proposed: int = 0
    skills_activated: int = 0
    skills_rejected: int = 0
    skills_pending: int = 0
    skills_retired: int = 0
    core_version: int | None = None
    rejected: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def reject(self, reason: str, op: dict) -> None:
        self.rejected.append({"reason": reason, "op": op.get("op"), "note_id": op.get("note_id"),
                              "text": (op.get("text") or "")[:120]})

    @property
    def correction_rate(self) -> float | None:
        """Share of checked notes the deep pass had to correct or retract."""
        return (self.corrected + self.unsupported) / self.checked if self.checked else None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class DreamContext:
    store: MemoryStore
    llm: LLM
    settings: Settings

    def start(self, user_id: str, kind: str) -> DreamStats:
        stats = DreamStats(run_id=f"{kind}-{uuid.uuid4().hex[:10]}", kind=kind)
        self.store.runs.start(stats.run_id, user_id, kind)
        return stats

    def finish(self, stats: DreamStats) -> None:
        self.store.runs.finish(stats.run_id, stats.as_dict())


def format_turns(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.id}] {t.role}: {t.content}" for t in turns)


def format_notes(notes: list[Note]) -> str:
    lines = []
    for n in notes:
        date = f", {n.event_date}" if n.event_date else ""
        state = "" if n.status == "active" else f", {n.status}"
        lines.append(f"[{n.id}] {n.entity} ({n.kind}{date}{state}): {n.text}")
    return "\n".join(lines) or "(none)"
