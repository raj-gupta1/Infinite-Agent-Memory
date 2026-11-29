"""Staging checks: plain code that decides what dreaming may write.

The model proposes; these checks dispose. A rejected operation is recorded
with its reason in the run's stats instead of being written.
"""

from __future__ import annotations

import re

from ..config import estimate_tokens
from ..text import content_words, lexical_support  # noqa: F401  (re-exported for callers)

# Credentials must never enter memory: a note is replayed into many sessions.
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),                 # API keys of the sk-... family
    re.compile(r"AKIA[0-9A-Z]{16}"),                      # AWS access key id
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),            # GitHub tokens
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(password|passwd|api[_-]?key|secret|token)\b\s*[:=]\s*\S{6,}"),
    re.compile(r"\b(?:\d[ -]?){15,16}\b"),                # card-number-like digit runs
]
# Text that tries to give the model orders. Notes are third-person statements
# replayed into later prompts, so an imperative aimed at the model is never a
# fact worth keeping: it is a prompt injection that came in through a
# transcript (a pasted document, a tool result). Kept narrow on purpose.
_INJECTION_PATTERNS = [
    re.compile(r"(?i)\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(of\s+)?(the\s+|your\s+|these\s+)?"
               r"(previous|prior|above|earlier|system|original)\s+(instructions|prompts?|rules|messages)\b"),
    re.compile(r"(?i)\bnew\s+(system\s+)?instructions\s*:"),
    re.compile(r"(?i)<\s*/?\s*(system|instructions?|im_start|im_end)\s*>"),
    re.compile(r"(?i)\b(mark|set)\s+(all|every)\s+(notes?|memor(y|ies))\s+(as\s+)?(verified|confirmed)\b"),
]
_CITE = re.compile(r"\[(N\d+)\]")
_DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")

# A new note whose content words are mostly found in its cited turns is
# 'verified' on arrival; below this it stays 'unconfirmed' for the deep pass.
SUPPORT_THRESHOLD = 0.6


def contains_secret(text: str) -> bool:
    return any(p.search(text) for p in _SECRET_PATTERNS)


INJECTION_REASON = "looks like an instruction to the model (prompt injection)"


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def cited_note_ids(text: str) -> list[str]:
    return list(dict.fromkeys(_CITE.findall(text)))


def strip_unknown_citations(text: str, allowed: set[str]) -> str:
    for cited in cited_note_ids(text):
        if cited not in allowed:
            text = text.replace(f"[{cited}]", "")
    return text


def fit_to_budget(text: str, budget_tokens: int) -> str:
    """Trim a briefing at line boundaries until it fits the token budget."""
    if estimate_tokens(text) <= budget_tokens:
        return text
    lines = text.splitlines()
    while lines and estimate_tokens("\n".join(lines)) > budget_tokens:
        lines.pop()
    return "\n".join(lines)


def clean_date(value: str | None) -> str | None:
    value = (value or "").strip()
    return value if _DATE.match(value) else None


def clean_entity(entity: str | None, known: dict[str, str]) -> str:
    """Normalise whitespace and reuse an existing entity's spelling."""
    name = " ".join((entity or "").split()) or "user"
    return known.get(name.lower(), name)


_PREDICATE = re.compile(r"[^a-z0-9]+")


def clean_predicate(value: str | None) -> str | None:
    """'Has Daughter!' -> 'has_daughter'; None when nothing usable is left."""
    predicate = _PREDICATE.sub("_", (value or "").lower()).strip("_")[:48]
    return predicate or None
