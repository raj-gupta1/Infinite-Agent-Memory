"""The scheduled deep pass at batch price: verify calls through the provider's Batch API.

Nobody waits for a scheduled deep pass, so its verify calls (the largest part
of it) can go through the batch API at about half price, with results within
24 hours. In two halves:

    submit   the verify step's requests are sent as one batch; the batch id and,
             per request, each note's version are stored (store.batches)
    collect  when the batch is done, a deep run applies the verdicts, then runs
             the steps that depend on them directly: pages, skills, injected context

A verdict is applied only if its note is unchanged since it was sent (same
version, still unconfirmed and active). A note that changed, a request that
failed, or a whole batch that failed stays unconfirmed for a later deep pass.
"Dream now" in the console and `agent-memory dream` stay direct: someone is
watching them.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from ..llm import BatchRequest, LLMError, LLMResult
from ..storage import DeferredBatch
from ..tracing import NULL, Trace
from .context import DreamStats, usage_tokens
from .dreamer import Dreamer
from .verification import VerifyBatch

log = logging.getLogger("agent_memory.dreaming")


class DeferredDeepPass:
    def __init__(self, dreamer: Dreamer):
        self.dreamer = dreamer
        self.store = dreamer.ctx.store
        self.llm = dreamer.ctx.llm

    def submit(self, user_id: str, trace: Trace = NULL) -> DeferredBatch | None:
        """Send the verify step as one batch. None when there is nothing to verify."""
        batches = self.dreamer.verify.jobs(user_id)
        if not batches:
            return None
        requests = [BatchRequest(f"verify-{i}", self.dreamer.verify.request(b)) for i, b in enumerate(batches)]
        batch_id = self.llm.submit_batch(requests)
        row = self.store.batches.add(batch_id, user_id, "verify", {
            r.custom_id: {n.id: n.version for n in b.notes} for r, b in zip(requests, batches)})
        trace.emit("deep_submitted", "Deep pass sent to the Batch API", batch=row.as_dict())
        log.info("deep pass for %s sent to the batch API: %s (%d notes, %d requests)",
                 user_id, batch_id, row.notes, len(requests))
        return row

    def collect(self, user_id: str, trace: Trace = NULL, min_interval: float = 0) -> list[DreamStats]:
        """Finish the deep pass of every batch of this user that is done. Batches asked about
        less than `min_interval` seconds ago are not asked again yet."""
        runs = []
        for row in self.store.batches.pending(user_id):
            if min_interval and row.checked_at and _age(row.checked_at) < min_interval:
                continue
            try:
                state = self.llm.batch_state(row.id)
            except LLMError as exc:  # asked again later
                self.store.batches.checked(row.id, f"status check failed: {exc}")
                continue
            if state.status == "pending":
                self.store.batches.checked(row.id, state.detail)
                continue
            if not self.store.batches.claim(row.id):  # another worker is applying it
                continue
            if state.status == "failed":
                self.store.batches.finish(row.id, "failed", state.detail)
                trace.emit("deep_batch_failed", "Batch failed; its notes stay unconfirmed", batch=row.id, detail=state.detail)
                log.warning("batch %s for %s failed: %s", row.id, user_id, state.detail)
                continue
            stats = self.dreamer.deep_pass(user_id, trace=trace, verify=lambda uid, s: self._apply(row, state.results, s),
                                           verify_title="Apply verdicts from the Batch API")
            self.store.batches.finish(row.id, "applied", state.detail, stats.run_id)
            runs.append(stats)
        return runs

    def _apply(self, row: DeferredBatch, results: dict, stats: DreamStats) -> None:
        jobs: list[VerifyBatch] = []
        outputs: list[dict | str | None] = []
        changed = 0
        for custom_id, versions in row.jobs.items():
            notes = []
            for note_id, version in versions.items():
                note = self.store.notes.get(note_id)
                if note and note.version == version and note.status == "active" and note.confidence == "unconfirmed":
                    notes.append(note)
                else:
                    changed += 1
            result = results.get(custom_id, f"verify {custom_id}: no result in the batch")
            if isinstance(result, LLMResult):
                # recorded now, inside the deep run's meter (the batch was billed when it ran)
                self.llm.usage_log.add("verify", result.usage, requests=1, model=result.model)
                stats.tokens_used += usage_tokens(result.usage)
                result = result.data
            jobs.append(VerifyBatch(notes, []))
            outputs.append(result)
        stats.inputs_expected = row.notes
        self.dreamer.ctx.trace.emit("verify_batch", "Batch API results", batch=row.id, requests=len(row.jobs),
                                    notes=row.notes, changed_since_sent=changed)
        self.dreamer.verify.apply(jobs, outputs, stats)


def _age(iso: str) -> float:
    return (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds()
