"""Helpers shared by routers: ownership checks and response shaping."""

from __future__ import annotations

from ...app import MemorySystem
from ...domain import Answer, Session
from ..errors import NotFound
from ..schemas import AnswerOut, SessionSummary


def require_session(system: MemorySystem, user_id: str, session_id: str) -> Session:
    """404 unless the session exists AND belongs to this user (no cross-user reads)."""
    session = system.store.transcripts.get_session(session_id)
    if session is None or session.user_id != user_id:
        raise NotFound(f"session {session_id} of user {user_id}")
    return session


def answer_out(answer: Answer) -> AnswerOut:
    return AnswerOut(id=answer.id, answer=answer.answer, abstained=answer.abstained, claims=answer.claims,
                     removed=answer.rejected_claims, evidence_turn_ids=answer.evidence_turn_ids)


def session_summary(system: MemorySystem, session: Session) -> SessionSummary:
    return SessionSummary(id=session.id, user_id=session.user_id, started_at=session.started_at,
                          turns=len(system.store.transcripts.session_turns(session.id)))
