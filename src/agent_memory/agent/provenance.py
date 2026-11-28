"""Provenance enforcement for answers.

Rule: the user sees only segments that pass two checks, so every fact about
past interactions that reaches the user is backed by a source turn.

The model writes its reply as segments, each marked `memory` (cites turn
ids) or `general` (no citation). Then:

1. Structural check (code): a memory segment must cite at least one turn,
   and only turns the model was shown (retrieved evidence, turns behind the
   injected context, turns found by memory_search, the live session).
2. Grounding check (one model call, configurable): does each memory
   segment's cited text actually say it? Is any general segment really an
   uncited claim about the past? Failing segments are removed.

The reply is assembled from the surviving segments. If every fact about the
past was removed, the reply becomes an abstention. The model's original
segments and each removal's reason are kept in the answer record, so the
check itself is inspectable (`agent-memory trace`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..domain import Claim
from ..text import lexical_support

NO_RECORD = "I don't have a record of that in our past conversations."


@dataclass
class SegmentResult:
    index: int
    text: str
    source: str  # "memory" or "general"
    turn_ids: list[str]
    kept: bool = True
    reason: str | None = None  # why it was removed
    support: float | None = None  # lexical support by the cited turns (memory segments)

    def remove(self, reason: str) -> None:
        self.kept = False
        self.reason = reason

    def as_dict(self) -> dict:
        return asdict(self)


def check_segments(raw: list[dict], evidence_turn_ids: set[str], turn_text: dict[str, str]) -> list[SegmentResult]:
    """Structural check: citations must exist and point at turns the model was shown."""
    results: list[SegmentResult] = []
    for i, seg in enumerate(raw):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        source = "memory" if seg.get("source") == "memory" else "general"
        cited = list(dict.fromkeys(seg.get("turn_ids") or [])) if source == "memory" else []
        r = SegmentResult(index=i, text=text, source=source, turn_ids=cited)
        if source == "memory":
            if not cited:
                r.remove("memory segment cites no turn")
            elif any(t not in evidence_turn_ids for t in cited):
                r.remove("cites a turn the model was not shown")
            else:
                r.support = round(lexical_support(text, [turn_text.get(t, "") for t in cited]), 2)
        results.append(r)
    return results


def apply_grounding(results: list[SegmentResult], verdicts: list[dict]) -> None:
    """Remove memory segments their turns do not support, and past facts posing as general."""
    by_index = {v.get("index"): v for v in verdicts}
    for r in results:
        verdict = by_index.get(r.index)
        if not r.kept or verdict is None:
            continue
        if r.source == "memory" and not verdict.get("supported", True):
            r.remove(f"cited turns do not support it: {verdict.get('reason', '')}".rstrip(": "))
        elif r.source == "general" and verdict.get("about_past"):
            r.remove(f"uncited claim about the past: {verdict.get('reason', '')}".rstrip(": "))


def assemble(results: list[SegmentResult], abstain: bool) -> tuple[str, bool, list[Claim], list[Claim]]:
    """What the user sees: the surviving segments, joined.

    Returns (text, abstained, supported claims, removed claims).
    """
    kept = [r for r in results if r.kept]
    removed = [r for r in results if not r.kept]
    claims = [Claim(text=r.text, turn_ids=r.turn_ids) for r in kept if r.source == "memory"]
    rejected = [Claim(text=r.text, turn_ids=r.turn_ids, reason=r.reason) for r in removed]
    if abstain:
        return (" ".join(r.text for r in kept) or NO_RECORD), True, claims, rejected
    if removed and not claims:
        return NO_RECORD, True, claims, rejected  # every fact about the past failed its check
    text = " ".join(r.text for r in kept)
    return (text or NO_RECORD), not text, claims, rejected


def grounding_request(results: list[SegmentResult], turn_text: dict[str, str]) -> str:
    """The text the grounding check reads: numbered segments with their cited turns."""
    lines = []
    for r in results:
        if not r.kept:
            continue
        lines.append(f"[{r.index}] ({r.source}) {r.text}")
        for t in r.turn_ids:
            lines.append(f"    cites [{t}]: {turn_text.get(t, '(missing)')}")
    return "Segments:\n" + "\n".join(lines)


def segments_payload(results: list[SegmentResult], turn_text: dict[str, str]) -> dict:
    return {"segments": [{**r.as_dict(), "cited_text": [turn_text.get(t, "") for t in r.turn_ids]} for r in results if r.kept]}
