"""Staging checks: plain code that decides what dreaming is allowed to write.

The model proposes; these checks dispose. A rejected operation is recorded
with its reason in the run's stats instead of being written.
"""

from __future__ import annotations

import re

from .config import estimate_tokens
from .store import _STOPWORDS

# Credentials must never enter memory: a note is replayed into many sessions.
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),                 # API keys of the sk-... family
    re.compile(r"AKIA[0-9A-Z]{16}"),                      # AWS access key id
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),            # GitHub tokens
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(password|passwd|api[_-]?key|secret|token)\b\s*[:=]\s*\S{6,}"),
    re.compile(r"\b(?:\d[ -]?){15,16}\b"),                # card-number-like digit runs
]

_WORD = re.compile(r"[A-Za-z0-9]+")
_CITE = re.compile(r"\[(N\d+)\]")


def contains_secret(text: str) -> bool:
    return any(p.search(text) for p in _SECRET_PATTERNS)


def content_words(text: str) -> set[str]:
    return {w for w in (m.lower() for m in _WORD.findall(text)) if len(w) > 2 and w not in _STOPWORDS}


def lexical_support(note_text: str, source_texts: list[str]) -> float:
    """Share of the note's content words that appear in its cited turns.

    A cheap first check that a note is grounded. Paraphrase and date
    resolution lower the score legitimately, so a low score marks a note
    'unconfirmed' (for the deep pass to verify with the model) rather than
    rejecting it.
    """
    words = content_words(note_text)
    if not words:
        return 1.0
    source = set().union(*(content_words(t) for t in source_texts)) if source_texts else set()
    return len(words & source) / len(words)


def cited_note_ids(text: str) -> list[str]:
    return list(dict.fromkeys(_CITE.findall(text)))


def fit_to_budget(text: str, budget_tokens: int) -> str:
    """Trim a briefing at line boundaries until it fits the token budget."""
    if estimate_tokens(text) <= budget_tokens:
        return text
    lines = text.splitlines()
    while lines and estimate_tokens("\n".join(lines)) > budget_tokens:
        lines.pop()
    return "\n".join(lines)
