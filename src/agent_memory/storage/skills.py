"""Procedural memory: the skills library, versioned.

Every change to a skill is a new row (a version). At most one version of a
(user, name) pair is active at a time; activating a new version marks the
previous one superseded. Proposals wait in status 'proposed' until the skill
gate accepts or rejects them. Global skills use user_id '*' and are seeded
from SKILL.md files; a user's learned skill with the same name shadows the
global one for that user.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from ..domain import Skill
from .database import Database, now_iso

GLOBAL = "*"

SCHEMA = """
CREATE TABLE IF NOT EXISTS skills (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    body TEXT NOT NULL,
    status TEXT NOT NULL,
    origin TEXT NOT NULL,
    source_note_ids TEXT NOT NULL DEFAULT '[]',
    gate_report TEXT NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS skills_user ON skills(user_id, name, status);
"""


def skill_hash(description: str, body: str) -> str:
    return hashlib.sha256(f"{description}\n{body}".encode()).hexdigest()[:16]


def parse_skill_file(path: Path) -> tuple[str, str, str]:
    """Read a SKILL.md: YAML-style front matter with name and description, then the body."""
    text = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        _, front, body = text.split("---", 2)
        for line in front.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip('"')
    name = meta.get("name") or path.parent.name
    description = meta.get("description", "")
    if not description:
        raise ValueError(f"{path}: a skill needs a description (when to use it)")
    return name, description, body.strip()


class SkillRepository:
    def __init__(self, db: Database):
        self.db = db

    def propose(self, user_id: str, name: str, description: str, body: str, *, origin: str = "learned",
                source_note_ids: list[str] | None = None) -> Skill:
        """Store a new version as a proposal (not yet visible to the agent)."""
        with self.db.transaction():
            row = self.db.execute("SELECT COALESCE(MAX(version), 0) FROM skills WHERE user_id = ? AND name = ?",
                                  (user_id, name)).fetchone()
            ts = now_iso()
            seq = int(self.db.execute(
                "INSERT INTO skills(user_id, name, description, body, status, origin, source_note_ids, content_hash, version,"
                " created_at, updated_at) VALUES (?,?,?,?,'proposed',?,?,?,?,?,?)",
                (user_id, name, description, body, origin, json.dumps(source_note_ids or []), skill_hash(description, body),
                 int(row[0]) + 1, ts, ts),
            ).lastrowid)
        skill = self.get(f"K{seq}")
        assert skill is not None
        return skill

    def activate(self, skill_id: str, report: dict | None = None) -> Skill:
        skill = self._require(skill_id)
        with self.db.transaction():
            self.db.execute(
                "UPDATE skills SET status = 'superseded', updated_at = ? WHERE user_id = ? AND name = ? AND status = 'active'",
                (now_iso(), skill.user_id, skill.name))
            self.db.execute("UPDATE skills SET status = 'active', gate_report = ?, updated_at = ? WHERE seq = ?",
                            (json.dumps(report or {}, sort_keys=True), now_iso(), int(skill_id[1:])))
        return self._require(skill_id)

    def reject(self, skill_id: str, report: dict | None = None) -> Skill:
        self.db.execute("UPDATE skills SET status = 'rejected', gate_report = ?, updated_at = ? WHERE seq = ?",
                        (json.dumps(report or {}, sort_keys=True), now_iso(), int(self._require(skill_id).id[1:])))
        return self._require(skill_id)

    def retire(self, user_id: str, name: str) -> int:
        return self.db.execute(
            "UPDATE skills SET status = 'retired', updated_at = ? WHERE user_id = ? AND name = ? AND status = 'active'",
            (now_iso(), user_id, name)).rowcount

    def get(self, skill_id: str) -> Skill | None:
        if not skill_id.startswith("K") or not skill_id[1:].isdigit():
            return None
        row = self.db.execute("SELECT * FROM skills WHERE seq = ?", (int(skill_id[1:]),)).fetchone()
        return self._skill(row) if row else None

    def active_for(self, user_id: str) -> list[Skill]:
        """What the agent can use: the user's active skills plus global ones they do not shadow."""
        rows = self.db.execute(
            "SELECT * FROM skills WHERE status = 'active' AND user_id IN (?, ?) ORDER BY name, user_id = ?",
            (user_id, GLOBAL, GLOBAL)).fetchall()
        chosen: dict[str, Skill] = {}
        for r in rows:
            chosen.setdefault(r["name"], self._skill(r))  # the user's own version sorts first
        return list(chosen.values())

    def find_active(self, user_id: str, name: str) -> Skill | None:
        for skill in self.active_for(user_id):
            if skill.name == name:
                return skill
        return None

    def list(self, user_id: str, *, statuses: tuple[str, ...] | None = None) -> list[Skill]:
        sql, params = "SELECT * FROM skills WHERE user_id = ?", [user_id]
        if statuses:
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
            params += list(statuses)
        return [self._skill(r) for r in self.db.execute(sql + " ORDER BY name, version", params)]

    def latest_learned_at(self, user_id: str) -> str | None:
        row = self.db.execute("SELECT MAX(created_at) FROM skills WHERE user_id = ? AND origin = 'learned'", (user_id,)).fetchone()
        return row[0] if row else None

    def sync_global(self, directory: Path) -> list[Skill]:
        """Seed global skills from <dir>/<name>/SKILL.md. Unchanged files are skipped."""
        added = []
        if not directory.is_dir():
            return added
        for path in sorted(directory.glob("*/SKILL.md")):
            name, description, body = parse_skill_file(path)
            current = self.find_active(GLOBAL, name)
            if current and current.user_id == GLOBAL and skill_hash(current.description, current.body) == skill_hash(description, body):
                continue
            skill = self.propose(GLOBAL, name, description, body, origin="seed")
            added.append(self.activate(skill.id, {"gate": "seed", "file": str(path)}))
        return added

    def _require(self, skill_id: str) -> Skill:
        skill = self.get(skill_id)
        if skill is None:
            raise ValueError(f"no skill {skill_id}")
        return skill

    @staticmethod
    def _skill(r: sqlite3.Row) -> Skill:
        return Skill(id=f"K{r['seq']}", user_id=r["user_id"], name=r["name"], description=r["description"], body=r["body"],
                     status=r["status"], origin=r["origin"], source_note_ids=json.loads(r["source_note_ids"]),
                     gate_report=json.loads(r["gate_report"]), version=r["version"], created_at=r["created_at"],
                     updated_at=r["updated_at"])
