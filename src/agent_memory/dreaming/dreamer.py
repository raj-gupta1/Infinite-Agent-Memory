"""The Dreaming agent: an offline job that maintains the memory store.

It holds no data of its own. Each pass reads the store, asks the model for
proposed changes, checks them in plain code (staging.py) and commits the
survivors as new versions. Transcripts are read-only to it.

    light pass  (after each session)  extraction.LightPass
    deep pass   (when the scheduler   verification.VerifyStep -> representations.PageStep
                 says so)             -> injected.CoreStep
"""

from __future__ import annotations

from ..config import Settings
from ..llm import LLM
from ..storage import MemoryStore
from .context import DreamContext, DreamStats
from .extraction import LightPass
from .injected import CoreStep
from .representations import PageStep
from .verification import VerifyStep


class Dreamer:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings):
        self.ctx = DreamContext(store=store, llm=llm, settings=settings)
        self.light = LightPass(self.ctx)
        self.verify = VerifyStep(self.ctx)
        self.pages = PageStep(self.ctx)
        self.core = CoreStep(self.ctx)

    def light_pass(self, user_id: str, session_ids: list[str] | None = None) -> DreamStats:
        """Extract and reconcile notes for every session not yet processed."""
        return self.light.run(user_id, session_ids)

    def deep_pass(self, user_id: str) -> DreamStats:
        """Verify unconfirmed notes, rebuild pages, recompile injected context."""
        stats = self.ctx.start(user_id, "deep")
        self.verify.run(user_id, stats)
        self.pages.run(user_id, stats)
        self.core.run(user_id, stats)
        self.ctx.finish(stats)
        return stats

    def run(self, user_id: str, *, deep: bool = True) -> list[DreamStats]:
        stats = [self.light_pass(user_id)]
        if deep:
            stats.append(self.deep_pass(user_id))
        return stats
