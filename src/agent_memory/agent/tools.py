"""Tools the answer model can call: memory_search and memory_write.

MemoryTools also owns the set of evidence the model has been shown, because
that set defines what a claim may cite: whatever memory_search returns
becomes citable the moment it is shown.
"""

from __future__ import annotations

from ..config import Settings
from ..domain import NOTE_KINDS, Note, Turn
from ..dreaming.staging import contains_secret
from ..retrieval import Evidence, Retriever, format_evidence
from ..storage import MemoryStore
from .prompts import MEMORY_SEARCH_TOOL, MEMORY_WRITE_TOOL


class MemoryTools:
    def __init__(self, store: MemoryStore, retriever: Retriever, settings: Settings, user_id: str,
                 evidence: Evidence, session_turn_ids: set[str]):
        self.store = store
        self.retriever = retriever
        self.settings = settings
        self.user_id = user_id
        self.evidence = evidence
        self.session_turn_ids = session_turn_ids
        self.log: list[dict] = []
        self.written: list[str] = []

    def definitions(self) -> list[dict]:
        if self.settings.max_tool_rounds <= 0:
            return []
        return [MEMORY_SEARCH_TOOL, MEMORY_WRITE_TOOL] if self.session_turn_ids else [MEMORY_SEARCH_TOOL]

    def handle(self, name: str, args: dict) -> str:
        if name == "memory_search":
            return self.search(args.get("query", ""))
        if name == "memory_write":
            return self.write(args)
        raise ValueError(f"unknown tool {name}")

    def search(self, query: str) -> str:
        more = self.retriever.search(self.user_id, query, budget_tokens=self.settings.evidence_budget_tokens // 2,
                                     exclude_turn_ids=self.evidence.turn_ids)
        new_turns = self.evidence.merge(more)
        self.log.append({"tool": "memory_search", "query": query, "new_turn_ids": [t.id for t in new_turns]})
        return format_evidence(self.store, Evidence(turns=new_turns, notes=more.notes, pages=more.pages))

    def write(self, args: dict) -> str:
        """In-session note writing, under the same rules as dreaming's staging:
        sources must be turns of this session, no credentials. Saved as
        unconfirmed; the next deep pass verifies it against the transcript."""
        result = self._write(args)
        if result.startswith("saved"):
            self.written.append(result.split()[1])
        self.log.append({"tool": "memory_write", "args": args, "result": result})
        return result

    def _write(self, args: dict) -> str:
        text = (args.get("text") or "").strip()
        sources = [t for t in args.get("source_turn_ids") or [] if t in self.session_turn_ids]
        if not text or not sources:
            return "refused: a note needs text and at least one source turn from this session"
        if contains_secret(text):
            return "refused: credentials are never stored in memory"
        note = self.store.notes.add(Note(
            id="new", user_id=self.user_id, entity=(args.get("entity") or "user").strip() or "user",
            kind=args.get("kind") if args.get("kind") in NOTE_KINDS else "fact", text=text,
            source_turn_ids=sources, confidence="unconfirmed"), op="memory_write")
        return f"saved {note.id}"


def history_messages(history: list[Turn]) -> list[dict]:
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
