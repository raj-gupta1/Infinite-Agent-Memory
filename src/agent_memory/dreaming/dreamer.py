"""The Dreaming agent: an offline job that maintains the memory store.

It holds no data of its own. Each pass reads the store, asks the model for
proposed changes, checks them in plain code (staging.py) and commits the
survivors as new versions. Transcripts are read-only to it.

    light pass  (after each session)  extraction.LightPass (notes, and an episode per topic thread)
    deep pass   (when the scheduler   verification.VerifyStep -> storylines.StorylineStep
                 says so)             -> representations.PageStep -> skills.SkillStep (gated)
                                      -> injected.CoreStep
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from ..config import Settings
from ..embeddings.index import VectorIndex
from ..llm import LLM
from ..meter import metered
from ..storage import MemoryStore
from ..tracing import NULL, Trace
from .context import DreamContext, DreamStats
from .extraction import LightPass
from .injected import CoreStep
from .representations import PageStep
from .skill_gate import SkillGate
from .skills import SkillStep
from .storylines import StorylineStep
from .verification import VerifyStep


class Dreamer:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings, skill_gate: SkillGate | None = None,
                 index: Callable[[], VectorIndex | None] | None = None):
        self.ctx = DreamContext(store=store, llm=llm, settings=settings)
        self.light = LightPass(self.ctx)
        self.verify = VerifyStep(self.ctx)
        self.storylines = StorylineStep(self.ctx, index)  # `index` is called only when linking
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
            t.emit("light_done", "Light pass finished", stats=stats.as_dict(), summary=stats.summary())
            return stats

    def estimate(self, user_id: str, session_ids: list[str] | None = None) -> dict:
        """What a run would do now and roughly how many input tokens it would send. No model calls.

        Input tokens only (outputs and reasoning are extra), at about 4 characters
        per token. The deep figures describe memory as it is now, before the light
        pass adds notes, so a deep pass right after a light pass costs more."""
        light = self.light.estimate(user_id, session_ids)
        deep = self._deep_estimate(user_id)
        return {"user_id": user_id, "light": light, "deep": deep,
                "input_tokens": light["input_tokens"] + deep["input_tokens"],
                "token_budget_per_pass": self.ctx.settings.dream_token_budget or None}

    def _deep_estimate(self, user_id: str) -> dict:
        verify, pages, core = self.verify.estimate(user_id), self.pages.estimate(user_id), self.core.estimate(user_id)
        skills = self.skills.estimate(user_id) if self.skills is not None else {"input_tokens": 0}
        return {"notes_to_verify": verify["notes"], "verify_calls": verify["calls"], "verify_tokens": verify["input_tokens"],
                "episodes_to_link": self.storylines.estimate(user_id)["episodes"],
                "pages_to_rebuild": pages["pages"], "page_calls": pages["calls"],
                "input_tokens": verify["input_tokens"] + pages["input_tokens"] + core["input_tokens"] + skills["input_tokens"]}

    def deep_pass(self, user_id: str, trace: Trace | None = None, *,
                  verify: Callable[[str, DreamStats], None] | None = None,
                  verify_title: str = "Verify unconfirmed notes") -> DreamStats:
        """Verify unconfirmed notes, rebuild pages, learn skills, recompile injected context.

        `verify` replaces the verify step: the deferred deep pass (deferred.py) passes
        one that applies verdicts already returned by the Batch API."""
        with self._traced(trace) as t:
            stats = self.ctx.start(user_id, "deep")
            deep = self._deep_estimate(user_id)
            stats.estimated_tokens = deep["input_tokens"] - (deep["verify_tokens"] if verify else 0)
            t.emit("deep", "Deep pass", run_id=stats.run_id, estimated_tokens=stats.estimated_tokens,
                   token_budget=stats.token_budget)
            steps: list[tuple[str, str, Callable[[str, DreamStats], None]]] = [
                ("verify", verify_title, verify or self.verify.run),
                ("storylines", "Link episodes into storylines", self.storylines.run),
                ("pages", "Rebuild wiki pages", self.pages.run),
            ]
            if self.skills is not None:
                steps.append(("skills", "Learn skills (gated)", self.skills.run))
            steps.append(("core", "Recompile injected context", self.core.run))
            for name, title, step in steps:
                before, rejected_before, errors_before = stats.counts(), len(stats.rejected), len(stats.errors)
                with t.span(name, title) as out, metered(stats.meter):  # also the skill gate's own calls
                    step(user_id, stats)
                    out["changes"] = stats.delta(before)
                    out["rejected"] = stats.rejected[rejected_before:]
                    out["errors"] = stats.errors[errors_before:]
                    if name == "core":
                        core = self.ctx.store.core.get(user_id)
                        out["version"] = core.version if core else None
                        out["body"] = core.body if core else None
            self.ctx.finish(stats)
            t.emit("deep_done", "Deep pass finished", stats=stats.as_dict(), summary=stats.summary())
            return stats

    def run(self, user_id: str, *, deep: bool = True, trace: Trace | None = None) -> list[DreamStats]:
        stats = [self.light_pass(user_id, trace=trace)]
        if deep:
            stats.append(self.deep_pass(user_id, trace=trace))
        return stats
