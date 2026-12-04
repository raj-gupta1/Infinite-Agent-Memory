"""Data types shared by the store, the Dreaming agent and the answer agent."""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, Field

Role = Literal["user", "assistant", "system", "tool"]
NoteKind = Literal["fact", "preference", "event", "plan", "rule"]
NoteStatus = Literal["active", "superseded", "retracted"]
Confidence = Literal["verified", "unconfirmed"]
NOTE_KINDS: list[str] = list(get_args(NoteKind))


class Session(BaseModel):
    id: str
    user_id: str
    started_at: str | None = None  # ISO 8601; benchmark adapters normalise their formats
    metadata: dict = Field(default_factory=dict)


class Turn(BaseModel):
    """One message in a session. Transcripts are append-only ground truth."""

    id: str
    session_id: str
    user_id: str
    idx: int
    role: Role
    content: str
    ts: str | None = None


class Note(BaseModel):
    """An atomic fact, preference, event or rule distilled from transcripts.

    Every note carries the transcript turns it came from (`source_turn_ids`),
    which is what makes claims built on it traceable.
    """

    id: str
    user_id: str
    entity: str
    kind: NoteKind
    text: str
    source_turn_ids: list[str]
    event_date: str | None = None  # when the thing happened, if stated or derivable
    observed_at: str | None = None  # when it was said (the source session's date)
    valid_from: str | None = None
    valid_to: str | None = None
    superseded_by: str | None = None
    status: NoteStatus = "active"
    confidence: Confidence = "unconfirmed"
    version: int = 1
    access_count: int = 0
    last_accessed: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    # Active notes this one disagrees with, where the transcripts do not show
    # which is right. Readers are shown both instead of a silent pick.
    conflicts_with: list[str] = Field(default_factory=list)


class Page(BaseModel):
    """A wiki page: what memory knows about one entity, built by dreaming."""

    id: str
    user_id: str
    entity: str
    title: str
    body: str
    source_note_ids: list[str] = Field(default_factory=list)
    version: int = 1
    updated_at: str | None = None


class CoreMemory(BaseModel):
    """Injected context: the small block loaded into every session."""

    user_id: str
    version: int
    body: str
    source_note_ids: list[str] = Field(default_factory=list)
    run_id: str | None = None
    updated_at: str | None = None


class Entity(BaseModel):
    """A node of the memory graph: a person, pet, place, project or thing."""

    id: str
    user_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)


class Relation(BaseModel):
    """A dated edge of the memory graph: subject --predicate--> object.

    The object is another entity or a literal value (a date, an amount).
    Every relation comes from one note and keeps that note's source turns, so
    a graph fact is as traceable as the note it was extracted with; when the
    note is superseded or retracted, so is the relation.
    """

    id: str
    user_id: str
    subject_id: str
    subject: str
    predicate: str
    object_id: str | None = None  # None when the object is a literal value
    object: str
    valid_from: str | None = None
    valid_to: str | None = None
    status: NoteStatus = "active"
    note_id: str | None = None
    source_turn_ids: list[str] = Field(default_factory=list)
    hop: int = 0  # distance from the query's entities, set by neighbourhood search

    def render(self) -> str:
        when = f" (from {self.valid_from}" + (f" until {self.valid_to})" if self.valid_to else ")") if self.valid_from else ""
        state = "" if self.status == "active" else f" [{self.status}]"
        return f"{self.subject} --{self.predicate}--> {self.object}{when}{state}"


SkillStatus = Literal["proposed", "active", "rejected", "superseded", "retired"]


class Skill(BaseModel):
    """Procedural memory: how to act for a kind of request.

    Global skills (user_id "*") ship with the system as SKILL.md files. Learned
    skills are written by dreaming from one user's rules and preferences; they
    cite the notes (and so the turns) they rest on, start as proposals, and
    become active only after passing the skill gate.
    """

    id: str
    user_id: str
    name: str
    description: str  # when to use it: the only part the model sees until it loads the skill
    body: str
    status: SkillStatus = "proposed"
    origin: Literal["seed", "learned", "manual"] = "learned"
    source_note_ids: list[str] = Field(default_factory=list)
    gate_report: dict = Field(default_factory=dict)
    version: int = 1
    created_at: str | None = None
    updated_at: str | None = None

    @property
    def is_global(self) -> bool:
        return self.user_id == "*"


class Claim(BaseModel):
    """One factual statement in an answer, with the turns that support it."""

    text: str
    turn_ids: list[str] = Field(default_factory=list)
    reason: str | None = None  # set when the provenance check removed it


class Answer(BaseModel):
    id: str | None = None
    user_id: str
    question: str
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    abstained: bool = False
    rejected_claims: list[Claim] = Field(default_factory=list)
    evidence_turn_ids: list[str] = Field(default_factory=list)
    asked_at: str | None = None
    usage: dict = Field(default_factory=dict)
    # requests and tokens of every model/embedding call made for this answer (meter.py)
    meter: dict = Field(default_factory=dict)
