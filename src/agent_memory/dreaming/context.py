"""Shared state for one dreaming run, how its inputs are rendered, and the
token budget every model call of a run goes through."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import dataclass, field

from ..config import Settings, estimate_tokens
from ..domain import Note, Turn
from ..llm import LLM, LLMResult
from ..meter import CallMeter, metered
from ..storage import MemoryStore
from ..tracing import NULL, Trace

log = logging.getLogger("agent_memory.dreaming")

# Bookkeeping fields: not changes to memory, so left out of counts()/delta().
_BOOKKEEPING = {"inputs_expected", "token_budget", "tokens_used", "estimated_tokens"}


def usage_tokens(usage: dict) -> int:
    """Everything a call was billed for: uncached, cached and cache-write input, plus output."""
    return sum(int(usage.get(k, 0) or 0) for k in
               ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"))


@dataclass
class DreamStats:
    run_id: str
    kind: str
    sessions: int = 0
    added: int = 0
    superseded: int = 0
    confirmed: int = 0
    retracted: int = 0
    conflicts: int = 0
    relations: int = 0
    checked: int = 0
    verified: int = 0
    corrected: int = 0
    unsupported: int = 0
    pages: int = 0
    episodes: int = 0  # light: episodes recorded (one per topic thread of a session)
    linked: int = 0  # deep: episodes linked into storylines
    storylines: int = 0  # deep: storylines started
    skills_proposed: int = 0
    skills_activated: int = 0
    skills_rejected: int = 0
    skills_pending: int = 0
    skills_retired: int = 0
    core_version: int | None = None
    # what this run was asked to do: sessions (light) or unconfirmed notes to check (deep)
    inputs_expected: int = 0
    # token budget: estimated before each call, replaced by the billed usage after it
    token_budget: int = 0
    tokens_used: int = 0
    estimated_tokens: int = 0
    skipped_for_budget: int = 0
    budget_exhausted: bool = False
    rejected: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    meter: CallMeter = field(default_factory=CallMeter, repr=False)  # this run's model calls

    def reject(self, reason: str, op: dict) -> None:
        self.rejected.append({"reason": reason, "op": op.get("op"), "note_id": op.get("note_id"),
                              "text": (op.get("text") or "")[:120]})

    @property
    def correction_rate(self) -> float | None:
        """Share of checked notes the deep pass had to correct or retract."""
        return (self.corrected + self.unsupported) / self.checked if self.checked else None

    def as_dict(self) -> dict:
        fields = {k: v for k, v in self.__dict__.items() if k != "meter"}
        return {**fields, "calls": self.meter.summary(), "summary": self.summary()}

    def counts(self) -> dict[str, int]:
        return {k: v for k, v in self.__dict__.items()
                if isinstance(v, int) and not isinstance(v, bool) and k not in _BOOKKEEPING}

    def summary(self) -> dict:
        """One flat line per run, for logs and dashboards: what was asked, what got done, what it cost."""
        processed = self.sessions if self.kind == "light" else self.checked
        return {
            "run_id": self.run_id, "kind": self.kind, "inputs": "sessions" if self.kind == "light" else "notes",
            "inputs_expected": self.inputs_expected, "inputs_processed": processed,
            "failures": len(self.errors), "rejected": len(self.rejected),
            "skipped_for_budget": self.skipped_for_budget, "budget_exhausted": self.budget_exhausted,
            "estimated_tokens": self.estimated_tokens, "tokens_used": self.tokens_used, "token_budget": self.token_budget,
            "model_requests": self.meter.summary()["requests"],
            "core_version": self.core_version,
            "changes": {k: v for k, v in self.counts().items() if v and k not in ("skipped_for_budget", "core_version")},
        }

    def delta(self, before: dict[str, int]) -> dict[str, int]:
        """What changed since `before` (a counts() snapshot), non-zero only."""
        return {k: v - before.get(k, 0) for k, v in self.counts().items() if v - before.get(k, 0)}


@dataclass
class DreamContext:
    store: MemoryStore
    llm: LLM
    settings: Settings
    trace: Trace = NULL  # set by Dreamer for the duration of a traced run
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def start(self, user_id: str, kind: str) -> DreamStats:
        stats = DreamStats(run_id=f"{kind}-{uuid.uuid4().hex[:10]}", kind=kind,
                           token_budget=max(0, self.settings.dream_token_budget))
        self.store.runs.start(stats.run_id, user_id, kind)
        return stats

    def reserve(self, stats: DreamStats, tokens: int) -> bool:
        """Charge `tokens` to the run if they fit its budget (0 = no budget).

        The first call of a run is always allowed, so one large session cannot
        block dreaming for ever. Steps run calls in parallel, so the estimate is
        reserved up front: concurrent calls cannot all pass the check at once."""
        with self._lock:
            if stats.token_budget and stats.tokens_used and stats.tokens_used + tokens > stats.token_budget:
                stats.budget_exhausted = True
                stats.skipped_for_budget += 1
                return False
            stats.tokens_used += tokens
            return True

    def ask(self, stats: DreamStats, *, route: str, instructions: str, user_content: str, **kwargs) -> LLMResult | None:
        """One model call under the run's token budget; None when the budget is spent.

        LLMError still propagates, as from llm.structured."""
        estimate = estimate_tokens(instructions) + estimate_tokens(user_content)
        if not self.reserve(stats, estimate):
            return None
        with metered(stats.meter):
            result = self.llm.structured(route=route, instructions=instructions, user_content=user_content, **kwargs)
        billed = usage_tokens(result.usage or {})
        if billed:
            with self._lock:
                stats.tokens_used += billed - estimate
        return result

    def finish(self, stats: DreamStats) -> None:
        self.store.runs.finish(stats.run_id, stats.as_dict())
        log.info("dream run %s", json.dumps(stats.summary(), sort_keys=True))  # one line per run, for cron logs


def format_turns(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.id}] {t.role}: {t.content}" for t in turns)


def format_notes(notes: list[Note]) -> str:
    lines = []
    for n in notes:
        date = f", {n.event_date}" if n.event_date else ""
        state = "" if n.status == "active" else f", {n.status}"
        if n.conflicts_with:
            state += f", conflicts with {', '.join(n.conflicts_with)}"
        lines.append(f"[{n.id}] {n.entity} ({n.kind}{date}{state}): {n.text}")
    return "\n".join(lines) or "(none)"
