"""The answer side of memory: use it in a session, with provenance.

For each user message:
  1. load the injected context (cache breakpoint 2)
  2. retrieve evidence for the message (hybrid search, token budget)
  3. ask the model for an answer plus claims citing turn ids; it may call
     memory_search for more evidence, and in a live chat memory_write
  4. enforce provenance (provenance.py) and store an answer record that
     `agent-memory trace` can show later
"""

from __future__ import annotations

from datetime import datetime, timezone

from .config import Settings
from .embeddings import Embedder, VectorIndex, make_embedder
from .llm import LLM
from .models import Answer, Note, Turn
from .prompts import ANSWER_INSTRUCTIONS, ANSWER_SCHEMA, MEMORY_SEARCH_TOOL, MEMORY_WRITE_TOOL, NOTE_KINDS
from .provenance import check_claims, claim_support, final_answer_text
from .retrieval import Evidence, Retriever, format_evidence
from .staging import contains_secret
from .store import MemoryStore


def injected_block(store: MemoryStore, user_id: str) -> str | None:
    """The injected context as one stable text block (same bytes until dreaming changes it)."""
    core = store.get_core(user_id)
    if core is None or not core.body.strip():
        return None
    notes = store.get_notes(core.source_note_ids)
    sources = "\n".join(f"[{n.id}] -> {', '.join(n.source_turn_ids)}" for n in notes)
    return (f"Injected context (memory briefing, version {core.version}):\n{core.body}\n\n"
            f"Sources of the notes cited above (cite these turn ids):\n{sources or '(none)'}")


class MemoryAgent:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings, embedder: Embedder | None = None):
        self.store = store
        self.llm = llm
        self.settings = settings
        if embedder is None and settings.resolved_embedder() != "none":
            embedder = make_embedder(settings)
        self.index = VectorIndex(store, embedder) if embedder is not None else None
        self.retriever = Retriever(store, settings, self.index)

    def answer(
        self,
        user_id: str,
        question: str,
        *,
        now: str | None = None,
        history: list[Turn] | None = None,
        current_turn: Turn | None = None,
        save: bool = True,
    ) -> Answer:
        """Answer one message. In a live chat, `history` holds the session's
        earlier turns and `current_turn` the logged turn of this message;
        both are citable, and memory_write is offered."""
        now = now or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        history = history or []
        live = [*history, current_turn] if current_turn else list(history)
        session_turn_ids = {t.id for t in live} if current_turn else set()
        evidence = self.retriever.search(user_id, question, exclude_turn_ids={t.id for t in live})
        core_block = injected_block(self.store, user_id)
        core = self.store.get_core(user_id)
        # Turns the injected context points to are citable too.
        if core:
            core_turns = self.store.get_turns(t for n in self.store.get_notes(core.source_note_ids) for t in n.source_turn_ids)
            evidence.merge(Evidence(turns=core_turns))
        # The current session's own turns are visible in the conversation, so they are citable.
        evidence.merge(Evidence(turns=live))

        tool_log: list[dict] = []
        written: list[str] = []

        def handle_tool(name: str, args: dict) -> str:
            if name == "memory_search":
                more = self.retriever.search(user_id, args.get("query", ""), budget_tokens=self.settings.evidence_budget_tokens // 2,
                                             exclude_turn_ids=evidence.turn_ids)
                new_turns = evidence.merge(more)
                tool_log.append({"tool": name, "query": args.get("query", ""), "new_turn_ids": [t.id for t in new_turns]})
                return format_evidence(self.store, Evidence(turns=new_turns, notes=more.notes, pages=more.pages))
            if name == "memory_write":
                result = self._memory_write(user_id, args, session_turn_ids)
                if result.startswith("saved"):
                    written.append(result.split()[1])
                tool_log.append({"tool": name, "args": args, "result": result})
                return result
            raise ValueError(f"unknown tool {name}")

        tools = []
        if self.settings.max_tool_rounds > 0:
            tools.append(MEMORY_SEARCH_TOOL)
            if session_turn_ids:
                tools.append(MEMORY_WRITE_TOOL)
        label = f"User message [{current_turn.id}]" if current_turn else "User message"
        shown = Evidence(turns=[t for t in evidence.turns if t.id not in {x.id for x in live}], notes=evidence.notes, pages=evidence.pages)
        user_content = (f"Current date: {now}\n\nEvidence retrieved for this message:\n{format_evidence(self.store, shown)}"
                        f"\n\n{label}: {question}")
        result = self.llm.structured(
            route="answer", instructions=ANSWER_INSTRUCTIONS, injected=core_block, user_content=user_content,
            history=_history_messages(history), schema=ANSWER_SCHEMA, effort=self.settings.answer_effort,
            tools=tools or None, tool_handler=handle_tool if tools else None, max_tool_rounds=self.settings.max_tool_rounds,
            payload={"question": question, "evidence_turns": [t.model_dump() for t in evidence.turns],
                     "notes": [n.model_dump() for n in evidence.notes]},
        )
        data = result.data
        supported, rejected = check_claims(data.get("claims", []), evidence.turn_ids)
        text, abstained = final_answer_text(data.get("answer", ""), bool(data.get("abstain")), supported, rejected)
        turn_text = {t.id: t.content for t in evidence.turns}
        answer = Answer(user_id=user_id, question=question, answer=text, claims=supported, abstained=abstained,
                        rejected_claims=rejected, evidence_turn_ids=sorted(evidence.turn_ids), asked_at=now, usage=result.usage)
        if save:
            record = answer.model_dump()
            record.update({
                "model_answer": data.get("answer", ""),
                "claim_support": claim_support(supported, turn_text),
                "evidence_note_ids": [n.id for n in evidence.notes],
                "core_version": core.version if core else None,
                "tool_calls": tool_log,
                "notes_written": written,
                "model": result.model,
            })
            answer.id = self.store.save_answer(record)
        return answer

    def _memory_write(self, user_id: str, args: dict, session_turn_ids: set[str]) -> str:
        """In-session note writing. Same rules as dreaming's staging: sources
        must be turns of this session, no credentials. Saved as unconfirmed;
        the next deep pass verifies it against the transcript."""
        text = (args.get("text") or "").strip()
        sources = [t for t in args.get("source_turn_ids") or [] if t in session_turn_ids]
        if not text or not sources:
            return "refused: a note needs text and at least one source turn from this session"
        if contains_secret(text):
            return "refused: credentials are never stored in memory"
        note = self.store.add_note(Note(
            id="new", user_id=user_id, entity=(args.get("entity") or "user").strip() or "user",
            kind=args.get("kind") if args.get("kind") in NOTE_KINDS else "fact", text=text,
            source_turn_ids=sources, confidence="unconfirmed"), op="memory_write")
        return f"saved {note.id}"


def _history_messages(history: list[Turn]) -> list[dict]:
    """Current-session turns as alternating messages (first must be user)."""
    messages: list[dict] = []
    for turn in history:
        role = "assistant" if turn.role == "assistant" else "user"
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n\n" + turn.content
        else:
            messages.append({"role": role, "content": turn.content})
    if messages and messages[0]["role"] == "assistant":
        messages.insert(0, {"role": "user", "content": "(conversation resumed)"})
    if messages and messages[-1]["role"] == "user":
        messages.append({"role": "assistant", "content": "(noted)"})
    return messages
