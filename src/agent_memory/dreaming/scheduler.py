"""When to dream.

The light pass is cheap (one model call per new session) and keeps notes
current, so it runs after every session. The deep pass (verify, pages,
injected context) costs more and is triggered by a policy:

- FixedPolicy: every N sessions.
- AdaptivePolicy (default): when accumulated "memory debt" reaches a
  threshold, and the threshold learns per user from what deep passes find.

    debt = sessions since the last deep pass
         + 0.5 x unconfirmed notes        (each needs verification)
         + 0.1 x notes changed since then  (pages and injected context are stale)

After each deep pass the threshold adapts to its correction rate (corrected
+ retracted / checked): many corrections mean memory drifts quickly for this
user, so dream sooner (threshold x 0.7); almost none means deep passes are
wasted, so dream later (x 1.3); bounded by [dream_min_n, dream_max_n]. The
threshold is stored per user, so what is learned survives restarts. The
starting threshold and the weights are hyper-parameters to tune offline on
the evaluation's dev split (accuracy against dreaming cost).

With settings.deep_batch_api (and a backend that can batch), a due deep pass
is sent to the Batch API instead of run (deferred.py); `collect` finishes it
when the results are back, and the threshold adapts then. While a user has a
batch out, no second one is sent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol

from ..config import Settings
from ..llm import can_batch
from ..storage import MemoryStore
from ..tracing import NULL, Trace
from .context import DreamStats
from .deferred import DeferredDeepPass
from .dreamer import Dreamer

UNCONFIRMED_WEIGHT = 0.5
CHANGED_WEIGHT = 0.1
HIGH_CORRECTION_RATE = 0.20
LOW_CORRECTION_RATE = 0.05
MIN_CHECKED_TO_ADAPT = 3


@dataclass(frozen=True)
class DreamSignals:
    user_id: str
    pending_sessions: int
    sessions_since_deep: int
    unconfirmed_notes: int
    notes_changed_since_deep: int

    @property
    def debt(self) -> float:
        return (self.sessions_since_deep + UNCONFIRMED_WEIGHT * self.unconfirmed_notes
                + CHANGED_WEIGHT * self.notes_changed_since_deep)


@dataclass(frozen=True)
class DreamDecision:
    light: bool
    deep: bool
    reason: str


class DreamPolicy(Protocol):
    name: str

    def deep_due(self, signals: DreamSignals, threshold: float) -> tuple[bool, str]: ...

    def adapt(self, threshold: float, stats: DreamStats) -> float: ...


class FixedPolicy:
    name = "fixed"

    def deep_due(self, signals: DreamSignals, threshold: float) -> tuple[bool, str]:
        due = signals.sessions_since_deep >= threshold
        return due, f"{signals.sessions_since_deep} sessions since the last deep pass (every {threshold:g})"

    def adapt(self, threshold: float, stats: DreamStats) -> float:
        return threshold


class AdaptivePolicy:
    name = "adaptive"

    def __init__(self, min_n: float, max_n: float):
        self.min_n = min_n
        self.max_n = max_n

    def deep_due(self, signals: DreamSignals, threshold: float) -> tuple[bool, str]:
        due = signals.debt >= threshold and signals.sessions_since_deep > 0
        return due, f"memory debt {signals.debt:.1f} vs threshold {threshold:.1f}"

    def adapt(self, threshold: float, stats: DreamStats) -> float:
        rate = stats.correction_rate
        if rate is None or stats.checked < MIN_CHECKED_TO_ADAPT:
            return threshold
        if rate > HIGH_CORRECTION_RATE:
            threshold *= 0.7
        elif rate < LOW_CORRECTION_RATE:
            threshold *= 1.3
        return min(self.max_n, max(self.min_n, threshold))


def make_policy(settings: Settings) -> DreamPolicy:
    if settings.dream_policy == "fixed":
        return FixedPolicy()
    if settings.dream_policy == "adaptive":
        return AdaptivePolicy(settings.dream_min_n, settings.dream_max_n)
    raise ValueError(f"unknown dream policy {settings.dream_policy!r} (adaptive or fixed)")


@dataclass
class ScheduleOutcome:
    decision: DreamDecision
    runs: list[DreamStats] = field(default_factory=list)
    threshold_before: float = 0.0
    threshold_after: float = 0.0
    batch: dict | None = None  # the deep pass sent to the Batch API, or the one still out

    def as_dict(self) -> dict:
        return {"light": self.decision.light, "deep": self.decision.deep, "reason": self.decision.reason,
                "threshold_before": round(self.threshold_before, 3), "threshold_after": round(self.threshold_after, 3),
                "batch": self.batch, "runs": [r.as_dict() for r in self.runs]}


class DreamScheduler:
    def __init__(self, store: MemoryStore, dreamer: Dreamer, settings: Settings, policy: DreamPolicy | None = None):
        self.store = store
        self.dreamer = dreamer
        self.settings = settings
        self.policy = policy or make_policy(settings)

    @cached_property
    def deferred(self) -> DeferredDeepPass:
        return DeferredDeepPass(self.dreamer)

    def uses_batch_api(self) -> bool:
        return self.settings.deep_batch_api and can_batch(self.dreamer.ctx.llm)

    def threshold(self, user_id: str) -> float:
        state = self.store.runs.scheduler_state(user_id)
        return float(state["threshold"]) if state else float(self.settings.dream_every_n)

    def signals(self, user_id: str) -> DreamSignals:
        last_deep = self.store.runs.last_finished(user_id, "deep")
        pending = len(self.store.runs.unprocessed_sessions(user_id, "light"))
        return DreamSignals(
            user_id=user_id,
            pending_sessions=pending,
            sessions_since_deep=self.store.runs.processed_since(user_id, "light", last_deep) + pending,
            unconfirmed_notes=self.store.notes.count_unconfirmed(user_id),
            notes_changed_since_deep=self.store.notes.count_changed_since(user_id, last_deep),
        )

    def decide(self, user_id: str) -> DreamDecision:
        s = self.signals(user_id)
        due, why = self.policy.deep_due(s, self.threshold(user_id))
        return DreamDecision(light=s.pending_sessions > 0, deep=due, reason=f"{self.policy.name}: {why}")

    def collect(self, user_id: str, trace: Trace = NULL, min_interval: float = 0) -> list[DreamStats]:
        """Finish deep passes whose Batch API results are back; adapt the threshold to each."""
        runs = self.deferred.collect(user_id, trace, min_interval)
        for stats in runs:
            self._adapt(user_id, stats, trace)
        return runs

    def _adapt(self, user_id: str, stats: DreamStats, trace: Trace) -> float:
        before = self.threshold(user_id)
        after = self.policy.adapt(before, stats)
        self.store.runs.save_scheduler_state(user_id, after, stats.correction_rate)
        trace.emit("adapt", "Threshold adapted", before=round(before, 3), after=round(after, 3),
                   correction_rate=stats.correction_rate)
        return after

    def run(self, user_id: str, trace: Trace = NULL, session_ids: list[str] | None = None) -> ScheduleOutcome:
        """Call after a session ends (or after a batch is ingested). `session_ids` limits the
        light pass to those chats (the memory saver's batch); None saves every pending one."""
        collected = self.collect(user_id, trace) if self.store.batches.pending(user_id) else []
        before = self.threshold(user_id)
        decision = self.decide(user_id)
        trace.emit("schedule", "Scheduler decision", policy=self.policy.name, threshold=round(before, 3),
                   signals={**self.signals(user_id).__dict__, "debt": round(self.signals(user_id).debt, 2)},
                   light=decision.light, deep=decision.deep, reason=decision.reason)
        outcome = ScheduleOutcome(decision=decision, runs=collected, threshold_before=before, threshold_after=before)
        if decision.light:
            outcome.runs.append(self.dreamer.light_pass(user_id, session_ids, trace=trace))
            decision = self.decide(user_id)  # the light pass may have added unconfirmed notes
            outcome.decision = DreamDecision(light=True, deep=decision.deep, reason=decision.reason)
            trace.emit("schedule", "Scheduler decision after the light pass", deep=decision.deep, reason=decision.reason)
        if not outcome.decision.deep:
            return outcome
        if self.uses_batch_api():
            waiting = self.store.batches.pending(user_id)
            if waiting:
                outcome.batch = {**waiting[0].as_dict(), "state": "waiting"}
                trace.emit("deep_waiting", "Deep pass waiting for the Batch API", batch=outcome.batch)
                return outcome
            sent = self.deferred.submit(user_id, trace)
            if sent is not None:
                outcome.batch = {**sent.as_dict(), "state": "sent"}
                return outcome
            # nothing to verify: the rest of the deep pass is a few calls, run it now
        stats = self.dreamer.deep_pass(user_id, trace=trace)
        outcome.runs.append(stats)
        outcome.threshold_after = self._adapt(user_id, stats, trace)
        return outcome
