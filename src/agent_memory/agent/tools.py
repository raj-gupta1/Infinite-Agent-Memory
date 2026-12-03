"""Tools the answer model can call: memory_search, memory_write, load_skill and open_thread.

MemoryTools also owns the set of evidence the model has been shown, because
that set defines what a claim may cite: whatever memory_search returns
becomes citable the moment it is shown.
"""

from __future__ import annotations

from ..config import Settings
from ..domain import NOTE_KINDS, Note, Skill, Turn
from ..dreaming.staging import contains_secret
from ..retrieval import Evidence, Retriever, format_evidence
from ..storage import MemoryStore
from ..tracing import NULL, Trace
from .prompts import LOAD_SKILL_TOOL, MEMORY_SEARCH_TOOL, MEMORY_WRITE_TOOL, OPEN_THREAD_TOOL


class MemoryTools:
    def __init__(self, store: MemoryStore, retriever: Retriever, settings: Settings, user_id: str,
                 evidence: Evidence, session_turn_ids: set[str], skills: list[Skill] | None = None,
                 trace: Trace = NULL, hidden_threads: dict[str, list[Turn]] | None = None):
        self.store = store
        self.retriever = retriever
        self.settings = settings
        self.user_id = user_id
        self.evidence = evidence
        self.session_turn_ids = session_turn_ids
        self.skills = {k.name: k for k in skills or []}
        self.log: list[dict] = []
        self.written: list[str] = []
        self.loaded_skills: list[str] = []
        self.trace = trace
        self.hidden_threads = hidden_threads or {}  # other topics of this chat, left out of the prompt
        self.opened_threads: list[str] = []

    def definitions(self) -> list[dict]:
        if self.settings.max_tool_rounds <= 0:
            return []
        tools = [MEMORY_SEARCH_TOOL]
        if self.skills:
            tools.append(LOAD_SKILL_TOOL)
        if self.session_turn_ids:
            tools.append(MEMORY_WRITE_TOOL)
        if self.hidden_threads:
            tools.append(OPEN_THREAD_TOOL)
        return tools

    def handle(self, name: str, args: dict) -> str:
        with self.trace.span("tool", f"Tool call: {name}", tool=name, args=args) as out:
            if name == "memory_search":
                result = self.search(args.get("query", ""))
            elif name == "memory_write":
                result = self.write(args)
            elif name == "load_skill":
                result = self.load_skill(args.get("name", ""))
            elif name == "open_thread":
                result = self.open_thread(args.get("thread", ""))
            else:
                raise ValueError(f"unknown tool {name}")
            out["log"] = self.log[-1] if self.log else None
            out["result"] = result[:1500]
        return result

    def load_skill(self, name: str) -> str:
        """Bodies load on demand: only the index sits in the prompt."""
        skill = self.skills.get(name)
        if skill is None:
            result = f"no skill named {name!r}; available: {', '.join(sorted(self.skills)) or 'none'}"
        else:
            self.loaded_skills.append(skill.id)
            result = f"# {skill.name} ({skill.id}, v{skill.version})\n{skill.body}"
        self.log.append({"tool": "load_skill", "name": name, "skill_id": skill.id if skill else None})
        return result

    def open_thread(self, thread: str) -> str:
        """An earlier topic of this chat, verbatim (most recent turns within the history budget).
        Its turns join the evidence, so they can be cited."""
        key = thread.strip().strip("[]").upper()
        turns = self.hidden_threads.get(key)
        if turns is None:
            result = f"no hidden topic {thread!r}; listed: {', '.join(sorted(self.hidden_threads)) or 'none'}"
        else:
            shown = recent_window(turns, self.settings.history_budget_tokens)
            self.evidence.merge(Evidence(turns=shown))
            self.opened_threads.append(key)
            skipped = f"({len(turns) - len(shown)} older turns not shown)\n" if len(shown) < len(turns) else ""
            result = skipped + "\n".join(f"[{t.id}] {t.role}: {t.content}" for t in shown)
        self.log.append({"tool": "open_thread", "thread": key, "found": turns is not None})
        return result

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


def recent_window(history: list[Turn], budget_tokens: int) -> list[Turn]:
    """The most recent session turns that fit the budget (always at least the last one).

    This is the in-session compaction: older turns leave the prompt but stay in
    the transcript layer, where retrieval can bring them back, with their ids,
    when they matter. Nothing is summarised away.
    """
    from ..config import estimate_tokens

    kept: list[Turn] = []
    used = 0
    for turn in reversed(history):
        cost = estimate_tokens(turn.content) + 8
        if kept and used + cost > budget_tokens:
            break
        kept.append(turn)
        used += cost
    return list(reversed(kept))
