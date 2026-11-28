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
from ..domain import Answer, Turn
from ..llm import LLM
from ..retrieval import Evidence, Retriever, format_evidence
from ..storage import MemoryStore
from .prompts import ANSWER_INSTRUCTIONS, ANSWER_SCHEMA
from .provenance import check_claims, claim_support, final_answer_text
from .tools import MemoryTools, history_messages


def injected_block(store: MemoryStore, user_id: str) -> str | None:
    """The injected context as one stable text block (same bytes until dreaming changes it)."""
    core = store.core.get(user_id)
    if core is None or not core.body.strip():
        return None
    sources = "\n".join(f"[{n.id}] -> {', '.join(n.source_turn_ids)}" for n in store.notes.get_many(core.source_note_ids))
    return (f"Injected context (memory briefing, version {core.version}):\n{core.body}\n\n"
            f"Sources of the notes cited above (cite these turn ids):\n{sources or '(none)'}")


class MemoryAgent:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings, retriever: Retriever):
        self.store = store
        self.llm = llm
        self.settings = settings
        self.retriever = retriever

    def answer(self, user_id: str, question: str, *, now: str | None = None, history: list[Turn] | None = None,
               current_turn: Turn | None = None, save: bool = True) -> Answer:
        """Answer one message. In a live chat, `history` holds the session's
        earlier turns and `current_turn` the logged turn of this message;
        both are citable, and memory_write is offered."""
        now = now or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        history = history or []
        live = [*history, current_turn] if current_turn else list(history)
        live_ids = {t.id for t in live}
        evidence = self.retriever.search(user_id, question, exclude_turn_ids=live_ids)
        shown = Evidence(turns=list(evidence.turns), notes=list(evidence.notes), pages=list(evidence.pages))

        core = self.store.core.get(user_id)
        if core:  # turns behind the injected context are citable too
            core_notes = self.store.notes.get_many(core.source_note_ids)
            evidence.merge(Evidence(turns=self.store.transcripts.get_turns(t for n in core_notes for t in n.source_turn_ids)))
        evidence.merge(Evidence(turns=live))  # the session's own turns are visible in the conversation

        tools = MemoryTools(self.store, self.retriever, self.settings, user_id, evidence,
                            live_ids if current_turn else set())
        definitions = tools.definitions()
        label = f"User message [{current_turn.id}]" if current_turn else "User message"
        result = self.llm.structured(
            route="answer", instructions=ANSWER_INSTRUCTIONS, injected=injected_block(self.store, user_id),
            user_content=f"Current date: {now}\n\nEvidence retrieved for this message:\n"
                         f"{format_evidence(self.store, shown)}\n\n{label}: {question}",
            history=history_messages(history), schema=ANSWER_SCHEMA, effort=self.settings.answer_effort,
            tools=definitions or None, tool_handler=tools.handle if definitions else None,
            max_tool_rounds=self.settings.max_tool_rounds,
            payload={"question": question, "evidence_turns": [t.model_dump() for t in evidence.turns],
                     "notes": [n.model_dump() for n in evidence.notes]},
        )
        data = result.data
        supported, rejected = check_claims(data.get("claims", []), evidence.turn_ids)
        text, abstained = final_answer_text(data.get("answer", ""), bool(data.get("abstain")), supported, rejected)
        answer = Answer(user_id=user_id, question=question, answer=text, claims=supported, abstained=abstained,
                        rejected_claims=rejected, evidence_turn_ids=sorted(evidence.turn_ids), asked_at=now,
                        usage=result.usage)
        if save:
            record = answer.model_dump()
            record.update({
                "model_answer": data.get("answer", ""),
                "claim_support": claim_support(supported, {t.id: t.content for t in evidence.turns}),
                "evidence_note_ids": [n.id for n in evidence.notes],
                "core_version": core.version if core else None,
                "tool_calls": tools.log,
                "notes_written": tools.written,
                "model": result.model,
            })
            answer.id = self.store.answers.save(record)
        return answer
