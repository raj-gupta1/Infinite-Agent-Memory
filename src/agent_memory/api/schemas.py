"""The HTTP contract: request and response bodies.

API types are kept separate from internal domain types where they differ
(requests, envelopes, pagination), so the internals can change without
breaking clients. Stable domain records (Note, Page, Skill, Relation,
CoreMemory) are returned as they are.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..domain import Claim, CoreMemory, Entity, Note, Page, Relation, Skill, Turn
from ..ingestion import SessionInput

__all__ = ["Claim", "CoreMemory", "Entity", "Note", "Page", "Relation", "Skill", "Turn", "SessionInput"]


class Problem(BaseModel):
    """RFC 7807 problem details, returned for every error."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
    request_id: str | None = None


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class Ready(BaseModel):
    status: Literal["ready", "not_ready"]
    database: bool
    llm: str
    model: str
    embedder: str
    missing_credentials: list[str] = Field(default_factory=list,
                                           description="API key variables the backend needs but the server lacks (names only)")


# ---------------------------------------------------------------------- ingestion / sessions

class IngestRequest(BaseModel):
    sessions: list[SessionInput] = Field(min_length=1, description="sessions with their turns; re-sending is a no-op")


class IngestResult(BaseModel):
    sessions_added: int
    sessions_seen: int
    turns_added: int
    turns_seen: int
    new_session_ids: list[str]


class SessionCreate(BaseModel):
    session_id: str | None = Field(None, description="omit to get a generated id")
    started_at: str | None = Field(None, description="ISO 8601; defaults to now")


class SessionSummary(BaseModel):
    id: str
    user_id: str
    started_at: str | None
    turns: int
    title: str | None = Field(None, description="the document's title, or the session's first user message, shortened")
    last_at: str | None = Field(None, description="time of the latest turn")
    kind: Literal["chat", "document"] = Field("chat", description="document: added with POST /memory")


class CompactionState(BaseModel):
    version: int
    summary: str
    summarised_turn_ids: list[str]
    thread: str | None = Field(None, description="the topic thread this summary is of (T1, T2…), when the chat has several")


class ContextState(BaseModel):
    """How much of the context budget the session uses in the next prompt."""
    tokens: int = Field(description="estimated tokens the session adds to the next prompt: summary + verbatim turns "
                                    "(of the current topic thread, when the chat has several)")
    budget_tokens: int = Field(description="compaction happens automatically above this")
    summary_tokens: int
    verbatim_turns: int
    summarised_turns: int
    thread: str | None = Field(None, description="the current topic thread (T1, T2…), when the chat has several; "
                                                 "each thread is compacted on its own")


class ChatMemoryState(BaseModel):
    """How much of a chat is not saved to memory yet, and whether a save is running."""
    session_id: str
    unsaved_turns: int
    unsaved_exchanges: int = Field(description="user turns not saved yet")
    unsaved_tokens: int
    last_turn_at: str | None = None
    saving: bool = Field(description="a save of this user's memory is queued or running")
    job_id: str | None = Field(None, description="that save's job: poll GET /v1/jobs/{id} for its result and call meter")
    reason: str | None = Field(None, description="after a reply: why the saver did or did not start a save")
    mode: str = Field(description="AGENT_MEMORY_SAVE_MODE: batched, every_reply or manual")
    idle_save_in_seconds: int | None = Field(None, description="if nothing else happens, the idle sweep will have saved "
                                             "this chat within about this many seconds (None: it will not, e.g. too little to save)")


class CacheState(BaseModel):
    """Whether the provider's prompt cache is likely still warm for this chat."""
    idle_seconds: int | None = Field(description="seconds since the chat's last turn (None: no turns yet)")
    ttl_seconds: int = Field(description="how long a cached prompt prefix lives unused (AGENT_MEMORY_CACHE_TTL_SECONDS)")
    likely_expired: bool
    prefix_tokens: int = Field(description="about how many tokens precede the next message (instructions, built-in "
                               "skills, injected context, session): re-cached in full when the cache has expired")


class ThreadState(BaseModel):
    id: str = Field(description="T1, T2, ... within the session")
    title: str = Field(description="named by the answer model's topic label; empty until it names it")
    turn_ids: list[str] = Field(description="the thread's turns (a reply is in the thread of its message)")


class EpisodeOut(BaseModel):
    id: str = Field(description="E1, E2, ...")
    session_id: str
    thread: str = Field(description="the topic thread of the session it covers (T1 when the chat never split)")
    title: str = Field(description="named by the light pass, in the call that extracts the notes")
    date: str | None
    note_ids: list[str] = Field(description="active notes extracted from its turns")
    turns: int


class StorylineOut(BaseModel):
    id: str = Field(description="S1, S2, ...")
    title: str = Field(description="the title of its first episode")
    entities: list[str]
    episodes: list[EpisodeOut] = Field(description="oldest first")


class StorylineList(BaseModel):
    """Episodes on the same topic across sessions, linked by the deep pass (no model call)."""
    storylines: list[StorylineOut] = Field(description="most episodes first")
    unlinked: list[EpisodeOut] = Field(description="episodes the next deep pass will link, or with nothing remembered")


class SessionDetail(SessionSummary):
    transcript: list[Turn]
    threads: list[ThreadState] = Field(default_factory=list, description="topic threads of this chat (one, until the "
                                       "chat is long enough to route messages; see AGENT_MEMORY_THREADS)")
    compaction: CompactionState | None = Field(None, description="the summary the next prompt uses (of the current "
                                               "topic thread, when the chat has several)")
    compactions: list[CompactionState] = Field(default_factory=list, description="with several topic threads, the "
                                               "latest summary of each thread (each thread is compacted on its own)")
    context: ContextState | None = None
    memory: ChatMemoryState | None = None
    cache: CacheState | None = None


class CompactRequest(BaseModel):
    keep_turns: int = Field(2, ge=0, le=50, description="recent turns to keep verbatim")


class CompactResult(BaseModel):
    compacted: bool
    detail: str
    compaction: CompactionState | None = None
    context: ContextState


class SessionList(BaseModel):
    items: list[SessionSummary]
    total: int
    limit: int
    offset: int


class MessageCreate(BaseModel):
    content: str = Field(min_length=1)
    now: str | None = Field(None, description="current date to reason with (ISO 8601); defaults to the session start")


class AnswerOut(BaseModel):
    id: str | None
    answer: str
    abstained: bool
    claims: list[Claim] = Field(description="facts about past interactions, each with its source turn ids")
    removed: list[Claim] = Field(description="statements the provenance check removed, with reasons")
    evidence_turn_ids: list[str]
    meter: dict = Field(default_factory=dict, description="model and embedding requests and tokens made for this answer: "
                        "`requests` counts API requests (tool rounds included), `calls` lists each step")


class MessageResult(BaseModel):
    user_turn_id: str
    reply_turn_id: str
    answer: AnswerOut
    compaction: dict = Field(default_factory=dict, description="whether this message triggered compaction, and its state")
    memory: ChatMemoryState | None = Field(None, description="the chat's unsaved conversation after this reply, and the "
                                           "save it started (batched saving: see the memory saver)")
    thread: dict | None = Field(None, description="topic routing of this message: its thread, the previous message's, "
                                "the decision (first, off, continue, new, return) and why, the similarity scores, the "
                                "search query, and the answer's topic label (which may move the message)")


class EndSession(BaseModel):
    dream: Literal["auto", "none", "light", "deep"] = "auto"
    background: bool = Field(False, description="run dreaming as a job and return 202 with its id")


# ---------------------------------------------------------------------- answers

class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    now: str | None = None


class TracedClaim(BaseModel):
    text: str
    turn_ids: list[str]
    sources: list[Turn]
    notes: list[Note]


class Trace(BaseModel):
    id: str
    user_id: str
    question: str
    answer: str
    asked_at: str | None
    claims: list[TracedClaim]
    removed: list[Claim]
    grounding: dict
    compaction: dict | None = None
    tool_calls: list[dict]
    skills_loaded: list[str]
    pipeline: list[dict] = Field(default_factory=list, description="the answer's pipeline trace: one event per step")
    record: dict = Field(description="the full stored answer record")


class AnswerSummary(BaseModel):
    id: str
    question: str
    answer: str
    abstained: bool
    asked_at: str | None
    claims: int
    removed: int
    has_pipeline: bool
    turn_id: str | None = Field(None, description="the user turn this answered, in a live session")


class AnswerList(BaseModel):
    items: list[AnswerSummary]
    total: int
    limit: int
    offset: int


class UserSummary(BaseModel):
    user_id: str
    sessions: int
    turns: int
    notes: int


# ---------------------------------------------------------------------- memory inspection

class NoteList(BaseModel):
    items: list[Note]
    total: int
    limit: int
    offset: int


class NoteDetail(BaseModel):
    note: Note
    sources: list[Turn]
    history: list[dict]


class GraphView(BaseModel):
    entities: list[Entity]
    relations: list[Relation]


class Stats(BaseModel):
    sessions: int
    turns: int
    notes: int
    pages: int
    answers: int


class SkillDecision(BaseModel):
    reason: str | None = None


# ---------------------------------------------------------------------- dreaming / jobs

class DreamRequest(BaseModel):
    mode: Literal["auto", "light", "deep"] = Field("deep", description="auto lets the scheduler decide; deep runs light then deep")
    background: bool = False
    session_ids: list[str] | None = Field(None, description="light mode only: process just these sessions")


class AddMemory(BaseModel):
    text: str = Field(min_length=1, max_length=100_000, description="notes, a document, anything to remember; paragraphs become turns")
    title: str | None = Field(None, max_length=200)


class AddMemoryResult(BaseModel):
    session_id: str
    turns_added: int
    title: str


class DreamResult(BaseModel):
    user_id: str
    mode: str
    decision: dict | None = None
    runs: list[dict]
    meter: dict = Field(default_factory=dict, description="model and embedding requests and tokens of this whole update "
                        "(passes and vector index); each run also carries its own model calls in `calls`")


class DreamRuns(BaseModel):
    runs: list[dict] = Field(description="dreaming runs, newest first, with their stats")
    policy: str
    threshold: float = Field(description="memory debt at which the next deep pass runs (learned per user when adaptive)")
    state: dict | None = None
    signals: dict = Field(description="the scheduler's inputs right now")
    next_decision: dict = Field(description="what the scheduler would run if the session ended now")
    estimate: dict | None = Field(None, description="rough input tokens for running both passes now, and the per-pass "
                                  "token budget (AGENT_MEMORY_DREAM_TOKEN_BUDGET); outputs and reasoning are extra")
    batches: list[dict] = Field(default_factory=list, description="scheduled deep passes sent to the Batch API "
                                "(AGENT_MEMORY_DEEP_BATCH_API), newest first: status submitted, applying, applied or failed")
    batch_api: bool = Field(False, description="whether scheduled deep passes go through the Batch API")


class Job(BaseModel):
    id: str
    kind: str
    user_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    created_at: str
    finished_at: str | None = None
    result: dict | None = None
    error: str | None = None
    progress: list[str] = Field(default_factory=list, description="latest progress lines (evaluation runs)")


class ForgetResult(BaseModel):
    sessions: int
    turns: int
    notes: int
    relations: int
    entities: int
    pages: int
    core_versions: int
    skills: int
    answers: int
    answer_traces_redacted: int = 0
    vectors: int
    sessions_requeued: int
    dry_run: bool
