"""Provenance enforcement for answers.

Rule: every factual claim about past interactions must cite transcript turns
that the answer model was actually shown. A claim that cites nothing, or
cites a turn outside the evidence, is removed. If no supported claim is left,
the answer becomes an abstention. The original model output is kept in the
answer record so the removal itself is inspectable.
"""

from __future__ import annotations

from .models import Claim
from .staging import lexical_support

NO_RECORD = "I don't have a record of that in our past conversations."


def check_claims(raw_claims: list[dict], evidence_turn_ids: set[str]) -> tuple[list[Claim], list[Claim]]:
    supported: list[Claim] = []
    rejected: list[Claim] = []
    for raw in raw_claims:
        text = (raw.get("text") or "").strip()
        cited = list(dict.fromkeys(raw.get("turn_ids") or []))
        valid = [t for t in cited if t in evidence_turn_ids]
        claim = Claim(text=text, turn_ids=valid)
        if text and valid and len(valid) == len(cited):
            supported.append(claim)
        elif text:
            rejected.append(Claim(text=text, turn_ids=cited))
    return supported, rejected


def final_answer_text(model_answer: str, abstained: bool, supported: list[Claim], rejected: list[Claim]) -> tuple[str, bool]:
    """Decide what the user sees.

    - abstention: shown as is (it makes no claim about the past)
    - all claims supported: the model's answer as written
    - some claims rejected: rebuilt from the supported claims only
    - none supported: abstain
    """
    if abstained:
        return (model_answer.strip() or NO_RECORD), True
    if not rejected and supported:
        return model_answer.strip(), False
    if supported:
        return " ".join(c.text for c in supported), False
    return NO_RECORD, True


def claim_support(claims: list[Claim], turn_text: dict[str, str]) -> list[float]:
    """Lexical support of each claim by its cited turns, for inspection."""
    return [round(lexical_support(c.text, [turn_text[t] for t in c.turn_ids if t in turn_text]), 2) for c in claims]
