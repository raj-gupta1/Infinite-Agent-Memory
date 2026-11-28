"""Answering with memory, with claim-level provenance.

For each user message:
  1. load the injected context (second cached prompt block)
  2. retrieve evidence (hybrid search within the token budget)
  3. ask the model for an answer plus claims citing turn ids; it may call
     memory_search for more evidence (and memory_write in a live chat)
  4. enforce provenance (provenance.py) and store an answer record that
     `agent-memory trace` can show later
"""

from __future__ import annotations

from datetime import datetime, timezone

from ..config import Settings
from ..domain import Answer, Skill, Turn
from ..llm import LLM, LLMError
from ..retrieval import Evidence, Retriever, format_evidence
from ..storage import MemoryStore
from .prompts import ANSWER_INSTRUCTIONS, ANSWER_SCHEMA, GROUND_INSTRUCTIONS, GROUND_SCHEMA, skills_index
from .provenance import apply_grounding, assemble, check_segments, grounding_request, segments_payload
from .tools import MemoryTools, history_messages, recent_window


def injected_block(store: MemoryStore, user_id: str, learned_skills: list[Skill] | None = None) -> str | None:
    """Per-user context as one stable block: the injected briefing plus the
    index of this user's learned skills. Same bytes until dreaming changes it,
    so it stays a prompt-cache hit for the whole session."""
    parts = []
    core = store.core.get(user_id)
    if core is not None and core.body.strip():
        sources = "\n".join(f"[{n.id}] -> {', '.join(n.source_turn_ids)}" for n in store.notes.get_many(core.source_note_ids))
        parts.append(f"Injected context (memory briefing, version {core.version}):\n{core.body}\n\n"
                     f"Sources of the notes cited above (cite these turn ids):\n{sources or '(none)'}")
    if learned_skills:
        parts.append("Skills learned for this user (load with load_skill):\n" + skills_index(learned_skills))
    return "\n\n".join(parts) or None


class MemoryAgent:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings, retriever: Retriever):
        self.store = store
        self.llm = llm
        self.settings = settings
        self.retriever = retriever

    def skills_for(self, user_id: str) -> list[Skill]:
        return self.store.skills.active_for(user_id) if self.settings.skills else []

    def answer(self, user_id: str, question: str, *, now: str | None = None, history: list[Turn] | None = None,
               current_turn: Turn | None = None, save: bool = True, skills: list[Skill] | None = None) -> Answer:
        """Answer one message. In a live chat, `history` holds the session's
        earlier turns and `current_turn` the logged turn of this message;
        both are citable, and memory_write is offered."""
        now = now or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        full_history = history or []
        history = recent_window(full_history, self.settings.history_budget_tokens)  # older turns: retrievable, not resent
        live = [*history, current_turn] if current_turn else list(history)
        live_ids = {t.id for t in live}
        session_ids = {t.id for t in full_history} | ({current_turn.id} if current_turn else set())
        evidence = self.retriever.search(user_id, question, exclude_turn_ids=live_ids)
        shown = Evidence(turns=list(evidence.turns), notes=list(evidence.notes), pages=list(evidence.pages))

        core = self.store.core.get(user_id)
        if core:  # turns behind the injected context are citable too
            core_notes = self.store.notes.get_many(core.source_note_ids)
            evidence.merge(Evidence(turns=self.store.transcripts.get_turns(t for n in core_notes for t in n.source_turn_ids)))
        evidence.merge(Evidence(turns=live))  # the session's own turns are visible in the conversation

        skills = self.skills_for(user_id) if skills is None else skills  # an override lets the gate compare
        global_skills = [k for k in skills if k.is_global]
        learned = [k for k in skills if not k.is_global]
        instructions = ANSWER_INSTRUCTIONS
        if global_skills:  # global skills change only on deploy: they belong to the frozen first block
            instructions += "\n\nSkills index:\n" + skills_index(global_skills)
        tools = MemoryTools(self.store, self.retriever, self.settings, user_id, evidence,
                            session_ids if current_turn else set(), skills)
        definitions = tools.definitions()
        label = f"User message [{current_turn.id}]" if current_turn else "User message"
        result = self.llm.structured(
            route="answer", instructions=instructions, injected=injected_block(self.store, user_id, learned),
            user_content=f"Current date: {now}\n\nEvidence retrieved for this message:\n"
                         f"{format_evidence(self.store, shown)}\n\n{label}: {question}",
            history=history_messages(history), schema=ANSWER_SCHEMA, effort=self.settings.answer_effort,
            tools=definitions or None, tool_handler=tools.handle if definitions else None,
            max_tool_rounds=self.settings.max_tool_rounds,
            payload={"question": question, "evidence_turns": [t.model_dump() for t in evidence.turns],
                     "notes": [n.model_dump() for n in evidence.notes]},
        )
        data = result.data
        turn_text = {t.id: t.content for t in evidence.turns}
        segments = check_segments(data.get("segments", []), evidence.turn_ids, turn_text)
        grounding = self._ground(segments, turn_text) if self.settings.verify_claims else {"status": "off"}
        text, abstained, supported, rejected = assemble(segments, bool(data.get("abstain")))
        usage = dict(result.usage)
        for k, v in grounding.pop("usage", {}).items():
            usage[k] = usage.get(k, 0) + v
        answer = Answer(user_id=user_id, question=question, answer=text, claims=supported, abstained=abstained,
                        rejected_claims=rejected, evidence_turn_ids=sorted(evidence.turn_ids), asked_at=now,
                        usage=usage)
        if save:
            record = answer.model_dump()
            record.update({
                "model_answer": " ".join((seg.get("text") or "").strip() for seg in data.get("segments", [])).strip(),
                "segments": [r.as_dict() for r in segments],
                "grounding": grounding,
                "claim_support": [r.support for r in segments if r.kept and r.source == "memory"],
                "evidence_note_ids": [n.id for n in evidence.notes],
                "core_version": core.version if core else None,
                "tool_calls": tools.log,
                "notes_written": tools.written,
                "skills_offered": [k.id for k in skills],
                "history_window": {"sent": len(history), "dropped": len(full_history) - len(history)},
                "skills_loaded": tools.loaded_skills,
                "model": result.model,
            })
            answer.id = self.store.answers.save(record)
        return answer

    def _ground(self, segments, turn_text: dict[str, str]) -> dict:
        """Grounding check (one call): remove memory segments their turns do not
        support and past facts posing as general text."""
        if not any(r.kept for r in segments):
            return {"status": "skipped"}
        try:
            result = self.llm.structured(
                route="ground", instructions=GROUND_INSTRUCTIONS, user_content=grounding_request(segments, turn_text),
                schema=GROUND_SCHEMA, effort="low", payload=segments_payload(segments, turn_text),
            )
        except LLMError as exc:
            return {"status": "error", "error": str(exc)}
        verdicts = result.data.get("segments", [])
        apply_grounding(segments, verdicts)
        return {"status": "checked", "verdicts": verdicts, "usage": result.usage}
