"""The Dreaming agent: an offline job that maintains the memory store.

It holds no data of its own. Each pass reads the store, asks the model for
proposed changes, checks them in plain code (staging.py) and commits the
survivors as new versions. Transcripts are read-only to it.

    light pass  (after each session)  extraction.LightPass
    deep pass   (when the scheduler   verification.VerifyStep -> representations.PageStep
                 says so)             -> skills.SkillStep (gated) -> injected.CoreStep
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from ..config import Settings
from ..llm import LLM
from ..storage import MemoryStore
from ..tracing import NULL, Trace
from .context import DreamContext, DreamStats
from .extraction import LightPass
from .injected import CoreStep
from .representations import PageStep
from .skill_gate import SkillGate
from .skills import SkillStep
from .verification import VerifyStep


class Dreamer:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings, skill_gate: SkillGate | None = None):
        self.ctx = DreamContext(store=store, llm=llm, settings=settings)
        self.light = LightPass(self.ctx)
        self.verify = VerifyStep(self.ctx)
        self.pages = PageStep(self.ctx)
        self.skills = SkillStep(self.ctx, skill_gate) if settings.skills else None
        self.core = CoreStep(self.ctx)

    @contextmanager
    def _traced(self, trace: Trace | None) -> Iterator[Trace]:
        previous = self.ctx.trace
        self.ctx.trace = trace if trace is not None else previous
        try:
            yield self.ctx.trace
        finally:
            self.ctx.trace = previous

    def light_pass(self, user_id: str, session_ids: list[str] | None = None, trace: Trace | None = None) -> DreamStats:
        """Extract and reconcile notes for every session not yet processed."""
        with self._traced(trace) as t:
            stats = self.light.run(user_id, session_ids)
            t.emit("light_done", "Light pass finished", stats=stats.as_dict())
            return stats

    def deep_pass(self, user_id: str, trace: Trace | None = None) -> DreamStats:
        """Verify unconfirmed notes, rebuild pages, learn skills, recompile injected context."""
        with self._traced(trace) as t:
            stats = self.ctx.start(user_id, "deep")
            t.emit("deep", "Deep pass", run_id=stats.run_id)
            steps: list[tuple[str, str, Callable[[str, DreamStats], None]]] = [
                ("verify", "Verify unconfirmed notes", self.verify.run),
                ("pages", "Rebuild wiki pages", self.pages.run),
            ]
            if self.skills is not None:
                steps.append(("skills", "Learn skills (gated)", self.skills.run))
            steps.append(("core", "Recompile injected context", self.core.run))
            for name, title, step in steps:
                before, rejected_before, errors_before = stats.counts(), len(stats.rejected), len(stats.errors)
                with t.span(name, title) as out:
                    step(user_id, stats)
                    out["changes"] = stats.delta(before)
                    out["rejected"] = stats.rejected[rejected_before:]
                    out["errors"] = stats.errors[errors_before:]
                    if name == "core":
                        core = self.ctx.store.core.get(user_id)
                        out["version"] = core.version if core else None
                        out["body"] = core.body if core else None
            self.ctx.finish(stats)
            t.emit("deep_done", "Deep pass finished", stats=stats.as_dict())
            return stats

    def run(self, user_id: str, *, deep: bool = True, trace: Trace | None = None) -> list[DreamStats]:
        stats = [self.light_pass(user_id, trace=trace)]
        if deep:
            stats.append(self.deep_pass(user_id, trace=trace))
        return stats
