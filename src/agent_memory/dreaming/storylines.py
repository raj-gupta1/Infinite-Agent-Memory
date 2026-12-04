"""Deep pass, step 2: link episodes into storylines (no model call).

The light pass records an episode per topic thread of each session (a title,
its turns, and through them its notes). This step links each new or changed
episode to the storyline it continues, so "the trip" in March and "the trip"
in May read as one story on the entity's wiki page (Membox's topic
continuity), instead of two unrelated lines.

How: an episode's text (its title and its active notes) is embedded, in one
batched request; each storyline keeps the running sum of its episodes'
vectors. The episode joins the most similar storyline when the similarity is
at least `storyline_link_above`, or `storyline_shared_entity` when the two
share an entity (other than the user); otherwise it starts a storyline of its
own. An episode with no notes (small talk) joins nothing. Without an embedder
the hashed bag-of-words embedder stands in, as for topic threads; it scores
related texts far lower than a real embedder (about 0.25 against 0.6), so
with it both bars are halved.

An episode that changed (its session continued) is re-embedded and stays in
its storyline. Forgetting a session dissolves the storylines it was in; their
other episodes are linked again here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..domain import Note
from ..embeddings.index import VectorIndex
from ..embeddings.offline import HashEmbedder
from ..storage.episodes import Episode, Storyline
from .context import DreamContext, DreamStats

_NOT_ENTITIES = {"user", "the user"}
_NOTES_PER_EPISODE = 12
_HASH_SCALE = 0.5  # the hashed bag-of-words embedder's similarities run about half a real one's


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class StorylineStep:
    def __init__(self, ctx: DreamContext, index: Callable[[], VectorIndex | None] | None = None):
        self.ctx = ctx
        self.store = ctx.store
        self._index = index or (lambda: None)
        self._hash = HashEmbedder()

    def estimate(self, user_id: str) -> dict:
        todo = self.store.episodes.to_link(user_id) if self.ctx.settings.storylines else []
        return {"episodes": len(todo), "input_tokens": 0}  # an embedding request, not a model call

    def notes_of(self, episode: Episode) -> list[Note]:
        return [n for n in self.store.notes.from_turns(episode.turn_ids)
                if n.user_id == episode.user_id and n.status == "active"]

    def _embed(self, texts: list[str]) -> tuple[list[np.ndarray], str]:
        index = self._index()
        if index is not None:
            return [_unit(v.astype(np.float32)) for v in index.embed_texts(texts)], index.model
        return self._hash.embed(texts), self._hash.model

    def run(self, user_id: str, stats: DreamStats) -> None:
        if not self.ctx.settings.storylines:
            return
        todo = self.store.episodes.to_link(user_id)
        if not todo:
            return
        work = [(ep, self.notes_of(ep)) for ep in todo]
        texts = [f"{ep.title}\n" + "\n".join(f"{n.entity}: {n.text}" for n in notes[:_NOTES_PER_EPISODE])
                 for ep, notes in work if notes]
        try:
            vectors, model = self._embed(texts) if texts else ([], "")
        except Exception as exc:  # left unlinked: the next deep pass tries again
            stats.errors.append(f"storylines: embedding failed: {exc}")
            return
        stories = {s.seq: s for s in self.store.episodes.storylines(user_id)}
        links, it = [], iter(vectors)
        with self.store.transaction():
            for ep, notes in work:
                if not notes:  # nothing remembered from it: no storyline to continue
                    self.store.episodes.set_link(ep, None, None, "")
                    continue
                vec = next(it)
                entities = {n.entity.lower() for n in notes} - _NOT_ENTITIES
                link = self._link(user_id, ep, vec, model, entities, stories, stats)
                links.append(link)
                stats.linked += 1
        self.ctx.trace.emit("links", "Episode links", embedder=model, links=links)

    def _link(self, user_id: str, ep: Episode, vec: np.ndarray, model: str, entities: set[str],
              stories: dict[int, Storyline], stats: DreamStats) -> dict:
        story = stories.get(ep.storyline) if ep.storyline is not None else None
        score, how = None, "kept"  # a changed episode stays in its storyline
        if story is not None and ep.vec is not None and ep.model == story.model and story.vec is not None:
            story.vec = story.vec - ep.vec  # take its old vector out of the sum
            story.n -= 1
        if story is None:
            best, score = self._best(vec, model, entities, stories)
            if best is not None:
                story, how = best, "joined"
            else:
                story, how = self.store.episodes.create_storyline(user_id, ep.title), "new"
                stories[story.seq] = story
                stats.storylines += 1
        if story.model != model or story.vec is None or story.n <= 0:
            story.vec, story.n, story.model = np.zeros_like(vec), 0, model
        story.vec = story.vec + vec
        story.n += 1
        story.entities |= entities
        self.store.episodes.save_storyline(story)
        self.store.episodes.set_link(ep, story.seq, vec, model)
        return {"episode": ep.id, "title": ep.title, "storyline": story.id, "storyline_title": story.title, "link": how,
                "score": None if score is None else round(score, 3), "entities": sorted(entities)}

    def _best(self, vec: np.ndarray, model: str, entities: set[str],
              stories: dict[int, Storyline]) -> tuple[Storyline | None, float | None]:
        s = self.ctx.settings
        scale = _HASH_SCALE if model.startswith("offline-hash") else 1.0
        best, best_score = None, None
        for story in stories.values():
            centroid = story.centroid(model)
            if centroid is None:
                continue
            score = float(vec @ centroid)
            bar = scale * (s.storyline_shared_entity if entities & story.entities else s.storyline_link_above)
            if score >= bar and (best_score is None or score > best_score):
                best, best_score = story, score
        if best is None:  # report the closest one anyway, for the trace
            scores = [float(vec @ c) for c in (st.centroid(model) for st in stories.values()) if c is not None]
            return None, max(scores) if scores else None
        return best, best_score
