"""The skill gate: a learned skill becomes active only if it helps.

- ReplayGate (default): re-answer a few of the user's own past requests (the
  ones most related to the skill) with and without the candidate, then ask a
  judge which reply better follows the instructions the skill was learned
  from. A/B order alternates per case to cancel position bias. The skill is
  accepted only if it wins more comparisons than it loses.
- ManualGate: leave the proposal pending for `agent-memory skills approve`.
- AutoGate: accept without evaluation (demos, tests).

Every result is stored on the skill as its gate report, so a reviewer can see
why it was accepted or rejected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from ..config import Settings
from ..domain import Skill, Turn
from ..llm import LLM, LLMError
from ..storage import MemoryStore
from .prompts import JUDGE_INSTRUCTIONS, JUDGE_SCHEMA

AnswerFn = Callable[[str, str, "str | None", list[Skill]], str]


@dataclass
class GateResult:
    accepted: bool
    pending: bool = False
    report: dict = field(default_factory=dict)


class SkillGate(Protocol):
    name: str

    def evaluate(self, user_id: str, candidate: Skill, current: list[Skill]) -> GateResult: ...


class AutoGate:
    name = "auto"

    def evaluate(self, user_id: str, candidate: Skill, current: list[Skill]) -> GateResult:
        return GateResult(accepted=True, report={"gate": "auto"})


class ManualGate:
    name = "manual"

    def evaluate(self, user_id: str, candidate: Skill, current: list[Skill]) -> GateResult:
        return GateResult(accepted=False, pending=True, report={"gate": "manual", "status": "awaiting approval"})


class ReplayGate:
    name = "replay"

    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings, answer: AnswerFn):
        self.store = store
        self.llm = llm
        self.settings = settings
        self.answer = answer
        self.cases = settings.skill_gate_cases

    def cost_estimate(self) -> int:
        """Rough tokens for one evaluation: two answers per case (instructions, injected context and
        evidence each) plus a judge call. Charged to the dreaming budget before the gate runs."""
        s = self.settings
        return self.cases * (2 * (s.evidence_budget_tokens + s.core_budget_tokens + 1500) + 1500)

    def replay_cases(self, user_id: str, candidate: Skill) -> list[Turn]:
        """The user's past requests most related to the skill (BM25 on its name and description)."""
        query = f"{candidate.name.replace('-', ' ')} {candidate.description}"
        hits = [t for t, _ in self.store.transcripts.search(user_id, query, k=self.cases * 4)
                if t.role == "user" and len(t.content.split()) >= 4]
        return hits[: self.cases]

    def evaluate(self, user_id: str, candidate: Skill, current: list[Skill]) -> GateResult:
        cases = self.replay_cases(user_id, candidate)
        if not cases:
            return GateResult(accepted=False, pending=True, report={"gate": "replay", "status": "no past requests to replay"})
        rules = [n.text for n in self.store.notes.get_many(candidate.source_note_ids)] or [candidate.body]
        without = [k for k in current if k.name != candidate.name]
        with_candidate = [*without, candidate]
        wins = losses = ties = 0
        details = []
        for i, turn in enumerate(cases):
            session = self.store.transcripts.get_session(turn.session_id)
            when = turn.ts or (session.started_at if session else None)
            try:
                base = self.answer(user_id, turn.content, when, without)
                new = self.answer(user_id, turn.content, when, with_candidate)
                a, b = (base, new) if i % 2 == 0 else (new, base)
                verdict = self.llm.structured(
                    route="skill_judge", instructions=JUDGE_INSTRUCTIONS,
                    user_content=(f"User message: {turn.content}\n\nStanding instructions:\n"
                                  + "\n".join(f"- {r}" for r in rules) + f"\n\nReply A:\n{a}\n\nReply B:\n{b}"),
                    schema=JUDGE_SCHEMA, effort=self.settings.dream_effort,
                    payload={"rules": rules, "a": a, "b": b},
                ).data
            except LLMError as exc:
                details.append({"turn": turn.id, "error": str(exc)})
                continue
            better = verdict.get("better", "tie")
            candidate_won = (better == "B") if i % 2 == 0 else (better == "A")
            candidate_lost = (better == "A") if i % 2 == 0 else (better == "B")
            wins, losses, ties = wins + candidate_won, losses + candidate_lost, ties + (better == "tie")
            details.append({"turn": turn.id, "candidate": "won" if candidate_won else "lost" if candidate_lost else "tie",
                            "reason": verdict.get("reason", "")})
        report = {"gate": "replay", "wins": wins, "losses": losses, "ties": ties, "cases": details}
        return GateResult(accepted=wins > losses, report=report)


def make_gate(settings: Settings, store: MemoryStore, llm: LLM, answer: AnswerFn | None) -> SkillGate:
    if settings.skill_gate == "auto":
        return AutoGate()
    if settings.skill_gate == "manual" or answer is None:
        return ManualGate()
    if settings.skill_gate == "replay":
        return ReplayGate(store, llm, settings, answer)
    raise ValueError(f"unknown skill gate {settings.skill_gate!r} (replay, manual or auto)")
