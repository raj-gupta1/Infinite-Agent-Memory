"""Memory graph: entities, aliases and dated relations, in the same SQLite file.

The graph is a representation layer next to wiki pages. It makes explicit
what notes state in prose (user --has_daughter--> Priya, Priya
--starts_kindergarten--> 2026-09), so retrieval can follow links across
sessions: a question about "my daughter" reaches a turn that only mentions
"Priya".

Design points:
- Entities are resolved by normalised name or alias, per user; `same_as`
  merges names.
- Every relation belongs to the note it was extracted with and copies that
  note's source turns: graph facts are as traceable as notes, and retire
  together with them (superseded / retracted, with valid_to).
- Search: FTS5 over entity names/aliases and over relation text
  ("subject predicate object"), then a bounded breadth-first walk. Each node
  contributes at most `per_node` relations, so hub nodes such as "user" never
  flood the result.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable

from ..domain import Entity, Relation
from ..text import fts_query
from .database import Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entity_aliases (
    user_id TEXT NOT NULL,
    alias TEXT NOT NULL,
    entity_seq INTEGER NOT NULL REFERENCES entities(seq),
    PRIMARY KEY (user_id, alias)
);
CREATE INDEX IF NOT EXISTS entity_aliases_entity ON entity_aliases(entity_seq);
CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts USING fts5(entity_seq UNINDEXED, user_id UNINDEXED, names);

CREATE TABLE IF NOT EXISTS relations (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    subject_seq INTEGER NOT NULL REFERENCES entities(seq),
    predicate TEXT NOT NULL,
    object_seq INTEGER REFERENCES entities(seq),
    object_value TEXT,
    valid_from TEXT,
    valid_to TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    note_id TEXT,
    source_turn_ids TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS relations_subject ON relations(subject_seq);
CREATE INDEX IF NOT EXISTS relations_object ON relations(object_seq);
CREATE INDEX IF NOT EXISTS relations_note ON relations(note_id);
CREATE INDEX IF NOT EXISTS relations_user ON relations(user_id, status);
CREATE VIRTUAL TABLE IF NOT EXISTS relations_fts USING fts5(relation_seq UNINDEXED, user_id UNINDEXED, text);
"""

_LEADING = re.compile(r"^(my|the|our|a|an)\s+")
SAME_AS = "same_as"


def normalise_name(name: str) -> str:
    """'  My  Daughter ' -> 'daughter'; used as the alias key."""
    key = " ".join(name.lower().split())
    return _LEADING.sub("", key).strip(" .,'\"") or key


def entity_id(seq: int) -> str:
    return f"E{seq}"


def relation_id(seq: int) -> str:
    return f"R{seq}"


class GraphRepository:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------------ entities

    def find_entity(self, user_id: str, name: str) -> Entity | None:
        row = self.db.execute("SELECT entity_seq FROM entity_aliases WHERE user_id = ? AND alias = ?",
                              (user_id, normalise_name(name))).fetchone()
        return self.entity(row[0]) if row else None

    def resolve_entity(self, user_id: str, name: str) -> Entity:
        """Find an entity by name or alias, creating it if new."""
        found = self.find_entity(user_id, name)
        if found:
            return found
        display = " ".join(name.split()) or "user"
        with self.db.transaction():
            seq = int(self.db.execute("INSERT INTO entities(user_id, name, created_at) VALUES (?,?,?)",
                                      (user_id, display, now_iso())).lastrowid)
            self.db.execute("INSERT OR IGNORE INTO entity_aliases(user_id, alias, entity_seq) VALUES (?,?,?)",
                            (user_id, normalise_name(display), seq))
            self._reindex_entity(seq, user_id)
        entity = self.entity(seq)
        assert entity is not None
        return entity

    def add_alias(self, user_id: str, name: str, alias: str) -> Entity:
        """Record that `alias` names the same entity as `name` (same_as)."""
        entity = self.resolve_entity(user_id, name)
        key = normalise_name(alias)
        existing = self.find_entity(user_id, alias)
        with self.db.transaction():
            if existing and existing.id != entity.id:
                # Two entities turn out to be one: point the other's aliases and edges here.
                old, new = int(existing.id[1:]), int(entity.id[1:])
                self.db.execute("UPDATE entity_aliases SET entity_seq = ? WHERE entity_seq = ?", (new, old))
                self.db.execute("UPDATE relations SET subject_seq = ? WHERE subject_seq = ?", (new, old))
                self.db.execute("UPDATE relations SET object_seq = ? WHERE object_seq = ?", (new, old))
                self.db.execute("DELETE FROM entities_fts WHERE entity_seq = ?", (old,))
            else:
                self.db.execute("INSERT OR REPLACE INTO entity_aliases(user_id, alias, entity_seq) VALUES (?,?,?)",
                                (user_id, key, int(entity.id[1:])))
            self._reindex_entity(int(entity.id[1:]), user_id)
        merged = self.entity(int(entity.id[1:]))
        assert merged is not None
        return merged

    def entity(self, seq: int) -> Entity | None:
        row = self.db.execute("SELECT * FROM entities WHERE seq = ?", (seq,)).fetchone()
        if not row:
            return None
        aliases = [r[0] for r in self.db.execute("SELECT alias FROM entity_aliases WHERE entity_seq = ? ORDER BY alias", (seq,))]
        return Entity(id=entity_id(seq), user_id=row["user_id"], name=row["name"], aliases=aliases)

    def entities_for_user(self, user_id: str) -> list[Entity]:
        seqs = [r[0] for r in self.db.execute(
            "SELECT DISTINCT e.seq FROM entities e JOIN entity_aliases a ON a.entity_seq = e.seq WHERE e.user_id = ? ORDER BY e.seq",
            (user_id,))]
        return [e for e in (self.entity(s) for s in seqs) if e]

    def _reindex_entity(self, seq: int, user_id: str) -> None:
        names = [r[0] for r in self.db.execute("SELECT alias FROM entity_aliases WHERE entity_seq = ?", (seq,))]
        display = self.db.execute("SELECT name FROM entities WHERE seq = ?", (seq,)).fetchone()[0]
        self.db.execute("DELETE FROM entities_fts WHERE entity_seq = ?", (seq,))
        self.db.execute("INSERT INTO entities_fts(entity_seq, user_id, names) VALUES (?,?,?)",
                        (seq, user_id, " ".join([display, *names])))

    # ------------------------------------------------------------------ relations

    def add_relation(self, user_id: str, subject: str, predicate: str, obj: str, *, object_is_entity: bool,
                     note_id: str | None, source_turn_ids: list[str], valid_from: str | None) -> Relation | None:
        """Add an edge. `same_as` records an alias instead and returns None."""
        if predicate == SAME_AS:
            self.add_alias(user_id, subject, obj)
            return None
        s = self.resolve_entity(user_id, subject)
        o = self.resolve_entity(user_id, obj) if object_is_entity else None
        ts = now_iso()
        with self.db.transaction():
            seq = int(self.db.execute(
                "INSERT INTO relations(user_id, subject_seq, predicate, object_seq, object_value, valid_from, note_id,"
                " source_turn_ids, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (user_id, int(s.id[1:]), predicate, int(o.id[1:]) if o else None, None if o else obj, valid_from, note_id,
                 json.dumps(list(dict.fromkeys(source_turn_ids))), ts, ts),
            ).lastrowid)
            text = f"{s.name} {predicate.replace('_', ' ')} {o.name if o else obj}"
            self.db.execute("INSERT INTO relations_fts(relation_seq, user_id, text) VALUES (?,?,?)", (seq, user_id, text))
        rel = self.relation(seq)
        assert rel is not None
        return rel

    def retire_for_note(self, note_id: str, status: str, valid_to: str | None) -> int:
        """A note was superseded or retracted: its relations follow."""
        cur = self.db.execute(
            "UPDATE relations SET status = ?, valid_to = COALESCE(?, valid_to), updated_at = ? WHERE note_id = ? AND status = 'active'",
            (status, valid_to, now_iso(), note_id),
        )
        return cur.rowcount

    def relation(self, seq: int) -> Relation | None:
        rows = self._relations("r.seq = ?", [seq])
        return rows[0] if rows else None

    def relations_for_user(self, user_id: str, *, status: str | None = "active") -> list[Relation]:
        if status:
            return self._relations("r.user_id = ? AND r.status = ?", [user_id, status])
        return self._relations("r.user_id = ?", [user_id])

    def relations_of(self, entity_ids: Iterable[str]) -> list[Relation]:
        seqs = [int(e[1:]) for e in dict.fromkeys(entity_ids)]
        if not seqs:
            return []
        marks = ",".join("?" * len(seqs))
        return self._relations(f"(r.subject_seq IN ({marks}) OR r.object_seq IN ({marks}))", [*seqs, *seqs])

    # ------------------------------------------------------------------ search

    def search_entities(self, user_id: str, query: str, k: int) -> list[Entity]:
        q = fts_query(query)
        if not q or k <= 0:
            return []
        rows = self.db.execute(
            "SELECT entity_seq FROM entities_fts WHERE entities_fts MATCH ? AND user_id = ? ORDER BY bm25(entities_fts) LIMIT ?",
            (q, user_id, k)).fetchall()
        return [e for e in (self.entity(r[0]) for r in rows) if e]

    def search_relations(self, user_id: str, query: str, k: int) -> list[Relation]:
        q = fts_query(query)
        if not q or k <= 0:
            return []
        seqs = [r[0] for r in self.db.execute(
            "SELECT relation_seq FROM relations_fts WHERE relations_fts MATCH ? AND user_id = ? ORDER BY bm25(relations_fts) LIMIT ?",
            (q, user_id, k))]
        by_seq = {int(r.id[1:]): r for r in self._relations(f"r.seq IN ({','.join('?' * len(seqs))})", seqs)} if seqs else {}
        return [by_seq[s] for s in seqs if s in by_seq]

    def neighbourhood(self, user_id: str, query: str, *, hops: int = 2, seeds_k: int = 5, per_node: int = 8,
                      limit: int = 30) -> list[Relation]:
        """Relations around the entities a query mentions, nearest first.

        Seeds: entities whose names match the query, plus both ends of
        relations whose text matches it (hop 0). Then a breadth-first walk:
        each newly reached entity adds up to `per_node` of its relations
        (active first, newest first).
        """
        seen: dict[str, Relation] = {}
        frontier: list[str] = []
        for rel in self.search_relations(user_id, query, k=seeds_k):
            if rel.id not in seen:
                seen[rel.id] = rel
            frontier += [rel.subject_id] + ([rel.object_id] if rel.object_id else [])
        frontier += [e.id for e in self.search_entities(user_id, query, k=seeds_k)]
        visited: set[str] = set()
        for hop in range(1, hops + 1):
            nodes = [n for n in dict.fromkeys(frontier) if n not in visited]
            if not nodes or len(seen) >= limit:
                break
            visited.update(nodes)
            frontier = []
            for node in nodes:
                edges = [r for r in self.relations_of([node]) if r.id not in seen]
                edges.sort(key=lambda r: (r.status != "active", -(int(r.id[1:]))))
                for rel in edges[:per_node]:
                    seen[rel.id] = rel.model_copy(update={"hop": hop})
                    frontier += [x for x in (rel.subject_id, rel.object_id) if x and x != node]
        ordered = sorted(seen.values(), key=lambda r: (r.hop, r.status != "active", -int(r.id[1:])))
        return ordered[:limit]

    # ------------------------------------------------------------------ rows

    def _relations(self, where: str, params: list[object]) -> list[Relation]:
        rows = self.db.execute(
            "SELECT r.*, s.name AS subject_name, o.name AS object_name FROM relations r"
            " JOIN entities s ON s.seq = r.subject_seq LEFT JOIN entities o ON o.seq = r.object_seq"
            f" WHERE {where} ORDER BY r.seq", params).fetchall()
        return [self._relation(r) for r in rows]

    @staticmethod
    def _relation(r: sqlite3.Row) -> Relation:
        return Relation(
            id=relation_id(r["seq"]), user_id=r["user_id"], subject_id=entity_id(r["subject_seq"]), subject=r["subject_name"],
            predicate=r["predicate"], object_id=entity_id(r["object_seq"]) if r["object_seq"] else None,
            object=r["object_name"] if r["object_seq"] else (r["object_value"] or ""), valid_from=r["valid_from"],
            valid_to=r["valid_to"], status=r["status"], note_id=r["note_id"], source_turn_ids=json.loads(r["source_turn_ids"]),
        )
