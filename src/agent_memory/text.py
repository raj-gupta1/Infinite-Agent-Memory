"""Text utilities shared by storage (FTS queries) and dreaming (support checks)."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her his how i if in
    into is it its me my of on or our she so than that the their them then there these they this to was we were
    what when where which who whom why will with would you your about after before did any all also just""".split()
)
# Same word boundaries as SQLite FTS5's unicode61 tokenizer: letters and digits only.
_TOKEN = re.compile(r"[A-Za-z0-9]+")


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def content_words(text: str) -> set[str]:
    """Lower-cased words of 3+ characters that are not stopwords."""
    return {w for w in tokens(text) if len(w) > 2 and w not in STOPWORDS}


def fts_query(text: str, max_terms: int = 24) -> str | None:
    """Turn free text into a safe FTS5 query: quoted terms joined with OR.

    Free text can contain FTS5 operators or punctuation that would be a
    syntax error, so every term is quoted. OR (not AND) keeps recall high;
    BM25 then ranks documents that match more and rarer terms first.
    """
    terms: list[str] = []
    for term in tokens(text):
        if len(term) < 2 or term in STOPWORDS or term in terms:
            continue
        terms.append(term)
        if len(terms) >= max_terms:
            break
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


def lexical_support(claim: str, source_texts: list[str]) -> float:
    """Share of a claim's content words that appear in its sources (0..1)."""
    words = content_words(claim)
    if not words:
        return 1.0
    source = set().union(*(content_words(t) for t in source_texts)) if source_texts else set()
    return len(words & source) / len(words)
