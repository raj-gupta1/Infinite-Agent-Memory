"""Deep pass, step 3: recompile the injected context within its budget.

The injected context is the only memory the agent sees without searching,
and it costs tokens in every session, so it holds what is useful in most
conversations: standing preferences and rules, the current state of ongoing
plans, the most-read facts, and an index of entity pages. Code enforces the
token budget, strips citations to unknown notes and lines with credentials,
and writes a new version only when the text changed (an unchanged block
keeps its prompt-cache entry valid).
"""

from __future__ import annotations

from ..config import estimate_tokens
from ..domain import Note, Page
from ..llm import LLMError
from .context import DreamContext, DreamStats, format_notes
from .prompts import CORE_INSTRUCTIONS, CORE_SCHEMA
from .staging import cited_note_ids, contains_secret, fit_to_budget, looks_like_injection, strip_unknown_citations


class CoreStep:
    def __init__(self, ctx: DreamContext):
        self.ctx = ctx
        self.store = ctx.store

    def _inputs(self, user_id: str) -> tuple[list[Note], list[Note], list[Page], int, str] | None:
        active = self.store.notes.for_user(user_id)
        if not active:
            return None
        standing = [n for n in active if n.kind in ("preference", "rule") or n.entity.lower() == "user"]
        ongoing = [n for n in active if n.kind == "plan"]
        popular = sorted(active, key=lambda n: -n.access_count)[:20]
        chosen = list({n.id: n for n in standing + ongoing + popular}.values())
        pages = self.store.pages.for_user(user_id)
        word_limit = int(self.ctx.settings.core_budget_tokens * 0.7)
        user_content = (f"Word limit: {word_limit}\n\nCandidate notes:\n{format_notes(chosen)}\n\n"
                        f"Entities with memory pages: {', '.join(p.entity for p in pages) or '(none)'}")
        return active, chosen, pages, word_limit, user_content

    def estimate(self, user_id: str) -> dict:
        inputs = self._inputs(user_id)
        return {"input_tokens": estimate_tokens(CORE_INSTRUCTIONS) + estimate_tokens(inputs[4]) if inputs else 0}

    def run(self, user_id: str, stats: DreamStats) -> None:
        inputs = self._inputs(user_id)
        if inputs is None:
            return
        active, chosen, pages, word_limit, user_content = inputs
        budget = self.ctx.settings.core_budget_tokens
        try:
            result = self.ctx.ask(
                stats, route="core", instructions=CORE_INSTRUCTIONS, user_content=user_content,
                schema=CORE_SCHEMA, effort=self.ctx.settings.dream_effort,
                payload={"notes": [n.model_dump() for n in chosen], "pages": [p.model_dump() for p in pages],
                         "word_limit": word_limit},
            )
        except LLMError as exc:
            stats.errors.append(f"core: {exc}")
            return
        if result is None:  # over budget: the current injected context stays
            return
        body = result.data.get("body", "")
        allowed = {n.id for n in active}
        body = "\n".join(line for line in body.splitlines() if not contains_secret(line) and not looks_like_injection(line))
        body = fit_to_budget(strip_unknown_citations(body, allowed).strip(), budget)
        current = self.store.core.get(user_id)
        if current and current.body == body:
            stats.core_version = current.version
            return
        core = self.store.core.set(user_id, body, [c for c in cited_note_ids(body) if c in allowed], stats.run_id)
        stats.core_version = core.version
