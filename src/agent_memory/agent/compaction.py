"""In-session compaction: keep a long live session inside the context limit.

Like the compaction in Claude's apps, older turns of the current session are
replaced in the prompt by a running summary once the session outgrows its
budget; the most recent turns stay verbatim. Differences that matter for
this system:

- Provenance survives: every summary line cites the turns it comes from, and
  those turns stay citable (their text is in the evidence the grounding check
  reads), so a fact from the compacted part is still traceable.
- Nothing is lost: the original turns stay in the transcript layer, where
  retrieval can bring them back verbatim.
- Incremental and persisted: each compaction folds the previous summary in,
  and is stored per session, so it survives restarts and the prompt prefix
  only changes when a compaction happens (cache-friendly between them).
- Fail-safe: if the summary call fails, the session falls back to a plain
  recent-turns window instead of breaking.
- Per topic thread: in a chat with several threads (threads.py), each thread
  is compacted on its own, so a summary never mixes topics. `thread` names
  it; 0 compacts the session as a whole (threads off).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..config import Settings, estimate_tokens
from ..domain import Turn
from ..llm import LLM, LLMError
from ..storage import MemoryStore
from ..tracing import NULL, Trace
from .prompts import COMPACT_INSTRUCTIONS, COMPACT_SCHEMA
from .tools import recent_window

_BRACKETS = re.compile(r"\[([^\[\]]+)\]")


@dataclass
class SessionContext:
    """What of the current session the answer model sees."""

    window: list[Turn]  # recent turns, sent verbatim
    summary: str | None = None  # running summary of everything before the window
    summary_turn_ids: list[str] = field(default_factory=list)
    version: int | None = None
    compacted_now: bool = False
    note: str | None = None  # e.g. why compaction fell back

    def as_record(self) -> dict:
        return {"version": self.version, "compacted_now": self.compacted_now, "summarised_turns": len(self.summary_turn_ids),
                "window_turns": len(self.window), "note": self.note}


def _tokens(turns: list[Turn]) -> int:
    return sum(estimate_tokens(t.content) + 8 for t in turns)


def keep_known_citations(summary: str, allowed: set[str]) -> str:
    """Drop cited ids outside the compacted range (the model may not invent sources)."""
    def fix(match: re.Match) -> str:
        ids = [i.strip() for i in match.group(1).split(",")]
        kept = [i for i in ids if i in allowed]
        return f"[{', '.join(kept)}]" if kept else ""
    return _BRACKETS.sub(fix, summary)


class Compactor:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings):
        self.store = store
        self.llm = llm
        self.settings = settings

    def prepare(self, session_id: str, history: list[Turn], trace: Trace = NULL, thread: int = 0,
                extra: dict | None = None) -> SessionContext:
        """`history` is the session's turns, or one thread's turns with `thread` set."""
        with trace.span("session", "Session context", session_id=session_id, history_turns=len(history),
                        history_tokens=_tokens(history), budget_tokens=self.settings.history_budget_tokens,
                        **(extra or {})) as out:
            context = self._prepare(session_id, history, thread=thread)
            out.update(context.as_record())
            out["summary"] = context.summary
            out["window_turn_ids"] = [t.id for t in context.window]
        return context

    def compact_now(self, session_id: str, history: list[Turn], keep_turns: int = 2, thread: int = 0) -> SessionContext:
        """Compact on request (like /compact in Claude's apps): everything but the last
        `keep_turns` turns goes into the cited summary, whatever the budget."""
        return self._prepare(session_id, history, force_keep=max(0, keep_turns), thread=thread)

    def _prepare(self, session_id: str, history: list[Turn], force_keep: int | None = None, thread: int = 0) -> SessionContext:
        s = self.settings
        if not s.compaction and force_keep is None:
            return SessionContext(window=recent_window(history, s.history_budget_tokens), note="compaction off")
        latest = self.store.compactions.latest(session_id, thread)
        upto = latest.upto_idx if latest else -1
        pending = [t for t in history if t.idx > upto]
        base = SessionContext(window=pending, summary=latest.summary if latest else None,
                              summary_turn_ids=list(latest.turn_ids) if latest else [], version=latest.version if latest else None)
        if force_keep is None and _tokens(pending) <= s.history_budget_tokens:
            return base  # within budget: reuse the stored summary unchanged (cache-stable)
        keep = pending[len(pending) - force_keep:] if force_keep is not None else recent_window(pending, s.compact_keep_tokens)
        to_compact = pending[: len(pending) - len(keep)]
        if not to_compact:
            return base
        allowed = set(base.summary_turn_ids) | {t.id for t in to_compact}
        previous = f"Previous briefing:\n{base.summary}\n\n" if base.summary else ""
        turns = "\n".join(f"[{t.id}] {t.role}: {t.content}" for t in to_compact)
        try:
            summary = self.llm.structured(
                route="compact", instructions=COMPACT_INSTRUCTIONS,
                user_content=f"Word limit: {s.compact_max_words}\n\n{previous}New turns to fold in:\n{turns}",
                schema=COMPACT_SCHEMA, effort="low",
                payload={"previous": base.summary, "turns": [t.model_dump() for t in to_compact]},
            ).data.get("summary", "").strip()
        except LLMError as exc:
            window = recent_window(pending, s.history_budget_tokens)
            return SessionContext(window=window, summary=base.summary, summary_turn_ids=base.summary_turn_ids,
                                  version=base.version, note=f"compaction failed, used a recent window: {exc}")
        summary = keep_known_citations(summary, allowed)
        saved = self.store.compactions.save(session_id, to_compact[-1].idx, summary,
                                            [*base.summary_turn_ids, *(t.id for t in to_compact)], thread=thread)
        return SessionContext(window=keep, summary=saved.summary, summary_turn_ids=saved.turn_ids, version=saved.version,
                              compacted_now=True)
