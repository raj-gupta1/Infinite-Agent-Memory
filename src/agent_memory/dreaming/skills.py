"""Deep pass, step 3: learn procedural memory (skills) from rules and preferences.

The model proposes skill operations from the user's rule and preference
notes; staging checks names, sizes, credentials and cited notes; each
create/update is stored as a versioned proposal and goes through the skill
gate (skill_gate.py) before it becomes active. The step is skipped when no
rule or preference note changed since the last learned skill.
"""

from __future__ import annotations

import re

from ..config import estimate_tokens
from ..domain import Note, Skill
from ..llm import LLMError
from ..storage import GLOBAL
from .context import DreamContext, DreamStats, format_notes
from .prompts import SKILL_INSTRUCTIONS, SKILL_SCHEMA
from .skill_gate import ManualGate, SkillGate
from .staging import INJECTION_REASON, contains_secret, looks_like_injection

_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,47}$")
MAX_DESCRIPTION = 240
MAX_BODY = 4000


class SkillStep:
    def __init__(self, ctx: DreamContext, gate: SkillGate | None = None):
        self.ctx = ctx
        self.store = ctx.store
        self.gate = gate or ManualGate()

    def _inputs(self, user_id: str) -> tuple[list[Note], list[Skill], str] | None:
        notes = [n for n in self.store.notes.for_user(user_id) if n.kind in ("rule", "preference")]
        if not notes:
            return None
        since = self.store.skills.latest_learned_at(user_id)
        if since and not any((n.updated_at or "") > since for n in notes):
            return None  # nothing new to learn from
        learned = self.store.skills.list(user_id, statuses=("active",))
        current = "\n\n".join(f"## {k.name} ({k.id})\nWhen: {k.description}\n{k.body}" for k in learned) or "(none)"
        return notes, learned, f"Rule and preference notes:\n{format_notes(notes)}\n\nSkills learned so far:\n{current}"

    def estimate(self, user_id: str) -> dict:
        """The proposal call only: the replay gate's cost depends on how many skills are proposed."""
        inputs = self._inputs(user_id)
        return {"input_tokens": estimate_tokens(SKILL_INSTRUCTIONS) + estimate_tokens(inputs[2]) if inputs else 0}

    def run(self, user_id: str, stats: DreamStats) -> None:
        inputs = self._inputs(user_id)
        if inputs is None:
            return
        notes, learned, user_content = inputs
        try:
            result = self.ctx.ask(
                stats, route="skill", instructions=SKILL_INSTRUCTIONS, user_content=user_content,
                schema=SKILL_SCHEMA, effort=self.ctx.settings.dream_effort,
                payload={"notes": [n.model_dump() for n in notes], "skills": [k.model_dump() for k in learned]},
            )
        except LLMError as exc:
            stats.errors.append(f"skills: {exc}")
            return
        if result is None:
            return
        ops = result.data.get("operations", [])
        for op in ops:
            self._apply(user_id, op, notes, {k.name for k in learned}, stats)

    def _apply(self, user_id: str, op: dict, notes: list[Note], learned: set[str], stats: DreamStats) -> None:
        name = (op.get("name") or "").strip().lower()
        if not _NAME.match(name):
            return stats.reject("bad skill name", {"op": "skill", "text": name})
        if op.get("op") == "retire":
            if name not in learned:
                return stats.reject("no learned skill to retire", {"op": "skill", "text": name})
            self.store.skills.retire(user_id, name)
            stats.skills_retired += 1
            return
        description = (op.get("description") or "").strip()
        body = (op.get("body") or "").strip()
        if not description or not body or len(description) > MAX_DESCRIPTION or len(body) > MAX_BODY:
            return stats.reject("skill description or body missing or too long", {"op": "skill", "text": name})
        if contains_secret(description) or contains_secret(body):
            return stats.reject("looks like a credential", {"op": "skill", "text": name})
        if looks_like_injection(description) or looks_like_injection(body):
            return stats.reject(INJECTION_REASON, {"op": "skill", "text": name})
        allowed = {n.id for n in notes}
        sources = [s for s in dict.fromkeys(op.get("source_note_ids") or []) if s in allowed]
        if not sources:
            return stats.reject("skill cites no rule or preference note", {"op": "skill", "text": name})
        # the replay gate answers past requests twice per case; it runs only if its estimate fits the budget
        if not self.ctx.reserve(stats, getattr(self.gate, "cost_estimate", lambda: 0)()):
            return  # not proposed: learned on a later run, since its notes are still newer than any learned skill
        proposal = self.store.skills.propose(user_id, name, description, body, origin="learned", source_note_ids=sources)
        stats.skills_proposed += 1
        current = self.store.skills.active_for(user_id)
        result = self.gate.evaluate(user_id, proposal, current)
        report = {**result.report, "run_id": stats.run_id}
        if result.accepted:
            self.store.skills.activate(proposal.id, report)
            stats.skills_activated += 1
        elif result.pending:
            stats.skills_pending += 1
        else:
            self.store.skills.reject(proposal.id, report)
            stats.skills_rejected += 1


__all__ = ["SkillStep", "GLOBAL"]
