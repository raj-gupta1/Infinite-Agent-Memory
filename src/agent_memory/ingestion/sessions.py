"""Ingest interactions into the transcript layer.

Input format (JSON list or JSONL, one session per line):

    {
      "session_id": "s1",
      "user_id": "alice",                 # optional, default "default"
      "started_at": "2026-03-01T10:00:00", # optional ISO 8601
      "turns": [
        {"role": "user", "content": "...", "ts": "...", "id": "s1:t0"},  # ts and id optional
        {"role": "assistant", "content": "..."}
      ]
    }

Turn ids default to "<session_id>:t<index>". Benchmark adapters keep the
benchmark's own turn ids so provenance can be scored against gold evidence.
Ingestion is idempotent: re-ingesting the same file adds nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from ..domain import Role, Session, Turn
from ..storage import MemoryStore


class TurnInput(BaseModel):
    role: Role
    content: str
    ts: str | None = None
    id: str | None = None


class SessionInput(BaseModel):
    session_id: str
    user_id: str = "default"
    started_at: str | None = None
    metadata: dict = Field(default_factory=dict)
    turns: list[TurnInput]


@dataclass
class IngestReport:
    sessions_added: int = 0
    sessions_seen: int = 0
    turns_added: int = 0
    turns_seen: int = 0
    new_session_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "sessions_added": self.sessions_added,
            "sessions_seen": self.sessions_seen,
            "turns_added": self.turns_added,
            "turns_seen": self.turns_seen,
            "new_session_ids": self.new_session_ids,
        }


def load_sessions(path: str | Path) -> list[SessionInput]:
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [SessionInput.model_validate(r) for r in records]


def turn_id_for(session_id: str, idx: int) -> str:
    return f"{session_id}:t{idx}"


def ingest_sessions(store: MemoryStore, sessions: list[SessionInput]) -> IngestReport:
    """Write sessions and their turns, all or nothing."""
    report = IngestReport()
    with store.transaction():
        for s in sessions:
            report.sessions_seen += 1
            added = store.transcripts.add_session(Session(id=s.session_id, user_id=s.user_id, started_at=s.started_at, metadata=s.metadata))
            if added:
                report.sessions_added += 1
                report.new_session_ids.append(s.session_id)
            for idx, t in enumerate(s.turns):
                report.turns_seen += 1
                turn = Turn(
                    id=t.id or turn_id_for(s.session_id, idx),
                    session_id=s.session_id,
                    user_id=s.user_id,
                    idx=idx,
                    role=t.role,
                    content=t.content,
                    ts=t.ts or s.started_at,
                )
                if store.transcripts.add_turn(turn):
                    report.turns_added += 1
    return report


def log_turn(store: MemoryStore, session: Session, role: Role, content: str, ts: str | None = None) -> Turn:
    """Append one live turn to a session (used by the chat loop)."""
    with store.transaction():
        store.transcripts.add_session(session)
        idx = store.transcripts.next_turn_idx(session.id)
        turn = Turn(id=turn_id_for(session.id, idx), session_id=session.id, user_id=session.user_id, idx=idx,
                    role=role, content=content, ts=ts or session.started_at)
        store.transcripts.add_turn(turn)
    return turn
