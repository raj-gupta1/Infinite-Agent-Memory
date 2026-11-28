"""Hybrid retrieval (the R in RAG) over the memory layers.

A message searches three layers, each two ways (BM25 via FTS5, and cosine
similarity over embeddings; see embeddings/):
  - notes  (distilled facts; each expands to the turns it cites)
  - pages  (wiki pages; the whole picture of an entity)
  - turns  (raw transcripts; catch what dreaming did not extract)
and the memory graph adds a third ranking: relations around the entities the
message mentions (up to `graph_hops` links away), each pointing to its note
and source turns. That is how a question about "my daughter" reaches a turn
that only says "Priya".

The rankings of each layer are fused with RRF. Turn candidates from
direct search and from note expansion are merged the same way, then cut to
the evidence token budget. The model always sees turns, because claims
must cite turns.
"""

from __future__ import annotations

from ..config import Settings, estimate_tokens
from ..domain import Turn
from ..embeddings import VectorIndex
from ..storage import MemoryStore
from .evidence import Evidence
from .fusion import RRF_K, rrf

MODES = ("hybrid", "bm25", "vector")


class Retriever:
    def __init__(self, store: MemoryStore, settings: Settings, index: VectorIndex | None = None):
        if settings.retrieval not in MODES:
            raise ValueError(f"unknown retrieval mode {settings.retrieval!r} ({', '.join(MODES)})")
        self.store = store
        self.settings = settings
        self.use_bm25 = settings.retrieval in ("hybrid", "bm25")
        self.index = index if settings.retrieval in ("hybrid", "vector") else None
        if settings.retrieval == "vector" and self.index is None:
            raise ValueError("vector retrieval needs an embedder (AGENT_MEMORY_EMBEDDER)")

    def _rankings(self, user_id: str, query: str) -> dict[str, list[list[str]]]:
        s = self.settings
        out: dict[str, list[list[str]]] = {"note": [], "turn": [], "page": []}
        if self.use_bm25:
            out["note"].append([n.id for n, _ in self.store.notes.search(user_id, query, k=s.notes_k, include_inactive=True)])
            out["turn"].append([t.id for t, _ in self.store.transcripts.search(user_id, query, k=s.turns_k)])
            out["page"].append([p.id for p, _ in self.store.pages.search(user_id, query, k=s.pages_k)])
        if s.graph:
            relations = self.store.graph.neighbourhood(user_id, query, hops=s.graph_hops, limit=s.graph_relations_k)
            out["relations"] = relations  # type: ignore[assignment]
            out["note"].append(list(dict.fromkeys(r.note_id for r in relations if r.note_id)))
            out["turn"].append(list(dict.fromkeys(t for r in relations for t in r.source_turn_ids)))
        if self.index is not None:
            self.index.sync(user_id)
            qvec = self.index.embed_query(query)
            for kind, k in (("note", s.notes_k), ("turn", s.turns_k), ("page", s.pages_k)):
                out[kind].append([item for item, _ in self.index.search(user_id, kind, qvec, k)])
        return out

    def search(self, user_id: str, query: str, *, budget_tokens: int | None = None,
               exclude_turn_ids: set[str] | None = None) -> Evidence:
        s = self.settings
        budget = budget_tokens if budget_tokens is not None else s.evidence_budget_tokens
        exclude = exclude_turn_ids or set()
        rankings = self._rankings(user_id, query)

        note_scores = rrf(*rankings["note"])
        notes = self.store.notes.get_many(sorted(note_scores, key=lambda i: -note_scores[i])[: s.notes_k])
        notes.sort(key=lambda n: n.status != "active")  # stable: active first, history after

        page_scores = rrf(*rankings["page"])
        wanted = sorted(page_scores, key=lambda i: -page_scores[i])[: s.pages_k]
        by_id = {p.id: p for p in self.store.pages.for_user(user_id)} if wanted else {}
        pages = [by_id[i] for i in wanted if i in by_id]

        scores = rrf(*rankings["turn"])
        for rank, note in enumerate(notes):
            weight = 1.0 if note.status == "active" else 0.5
            for tid in note.source_turn_ids:
                scores[tid] = scores.get(tid, 0.0) + weight / (RRF_K + rank)
        ranked = sorted((tid for tid in scores if tid not in exclude), key=lambda tid: -scores[tid])

        turns_by_id = {t.id: t for t in self.store.transcripts.get_turns(ranked)}
        used = (sum(estimate_tokens(n.text) + 12 for n in notes) + sum(estimate_tokens(p.body) for p in pages)
                + sum(estimate_tokens(r.render()) + 8 for r in rankings.get("relations", [])))  # type: ignore[union-attr]
        chosen: list[Turn] = []
        for tid in ranked:
            turn = turns_by_id.get(tid)
            if turn is None:
                continue
            cost = estimate_tokens(turn.content) + 16
            if used + cost > budget and chosen:
                continue  # skip turns that do not fit; a shorter one later may
            chosen.append(turn)
            used += cost
        if notes:
            self.store.notes.touch(n.id for n in notes)
        relations = rankings.get("relations", [])
        return Evidence(turns=chosen, notes=notes, pages=pages, relations=relations)  # type: ignore[arg-type]
