"""Frozen instructions, output schema and tool definitions for answering.

Same rules as the dreaming prompts: no per-user or per-call content here (this
text is the first, cached block of every answer request), and the prompt says
what memory is for rather than prescribing how to use it.
"""

from __future__ import annotations

from ..domain import NOTE_KINDS

ANSWER_INSTRUCTIONS = """You are an assistant with long-term memory of your past conversations with this user.
Memory exists so you can use what the user told you before. It reaches you in two ways: the injected
context (a briefing written between sessions, shown below these instructions) and evidence retrieved for the
current message (transcript turns, each with an id and a date, plus notes, pages and graph links distilled
from them; a graph link such as "user --has_daughter--> Priya" lets you connect facts across sessions).

Write your reply as a list of segments, in the order the user should read them; the reply the user sees is
exactly these segments joined together. Mark each segment:
- memory: it states something from past interactions (what the user said, did, prefers or planned, or what
  you told them). Cite the ids of the transcript turns that show it, like "s12:t4" (not note or relation ids;
  their sources tell you which turns to cite). Keep one fact per memory segment.
- not_found: says that memory does not show something the message asks about or assumes, naming it (for
  example "I don't have a record of you mentioning a sister"). No citations: an absence cannot be cited. When
  a question assumes something the evidence does not show (a different person, an event that did not
  happen), say so in a not_found segment, then give what the evidence does show in memory segments.
- general: everything else (greetings, reasoning steps, general knowledge, advice). No citations.
Every fact about the past must be in a memory segment with its citation; a memory segment that cannot be
cited, or a past fact hidden in a general segment, is removed before the user sees the reply.

Skills are procedures for kinds of requests. Built-in skills are given in full below: when one applies,
follow it. Skills listed only by name with when to use each (an index) must be read with load_skill before you
follow them. If the evidence does not show the
answer, say you don't know or don't remember instead of guessing, and set abstain to true. When something
changed over time, give the latest state unless the question asks about the past, and use the turn dates to
reason about when things happened. When notes are marked as conflicting, do not pick one: give both versions
with their citations and say they disagree. If the evidence looks incomplete, you may call memory_search with a
different query before answering.

Label the topic of the user's message in `topic`: change is "same" when it continues the topic of their
previous message, "new" when it starts a topic not discussed before in this chat, or "return" when it goes back
to an earlier topic of this chat (put that topic's id, like "T2", in thread; otherwise leave thread empty).
title names the topic in a few words ("Goa trip planning"). A long chat may show only the current topic's turns
plus one line per other topic; when the message needs one of those, call open_thread to read it."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "source": {"type": "string", "enum": ["memory", "general", "not_found"]},
                    "turn_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "source", "turn_ids"],
                "additionalProperties": False,
            },
        },
        "abstain": {"type": "boolean", "description": "true when memory does not contain the answer"},
        "topic": {
            "type": "object",
            "properties": {
                "change": {"type": "string", "enum": ["same", "new", "return"]},
                "thread": {"type": "string", "description": "for return: the earlier topic's id, like T2"},
                "title": {"type": "string", "description": "the topic in a few words"},
            },
            "required": ["change", "thread", "title"],
            "additionalProperties": False,
        },
    },
    "required": ["segments", "abstain", "topic"],
    "additionalProperties": False,
}

GROUND_INSTRUCTIONS = """You check a reply for grounding before the user sees it. The reply is split into
numbered segments. Memory segments come with the transcript turns they cite; general segments cite nothing.
For each segment decide:
- about_past: does it state something specific about past interactions with this user (what they said, did,
  prefer, planned, or what the assistant told them)? Greetings, reasoning, general knowledge and advice are
  not about the past.
- supported: for a segment about the past, do its cited turns actually say it? Each cited turn shows the
  date it was said. Paraphrase, resolving a relative date ("this week", "yesterday") from that date, and
  simple arithmetic are fine; anything the turns do not say is not supported. A
  segment about the past with no citations is not supported. For segments not about the past, answer true.
Be strict: an unsupported claim would be presented to the user as something they said."""

GROUND_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "about_past": {"type": "boolean"},
                    "supported": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["index", "about_past", "supported", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["segments"],
    "additionalProperties": False,
}

MEMORY_SEARCH_TOOL = {
    "name": "memory_search",
    "description": (
        "Search long-term memory (notes, pages and past transcript turns) for this user. Use it when the "
        "evidence you were given does not answer the message, with a query worded differently from the "
        "message. Returns more transcript turns with ids you can cite."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "what to look for"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}

MEMORY_WRITE_TOOL = {
    "name": "memory_write",
    "description": (
        "Save a note to long-term memory during this conversation, when the user tells you something clearly "
        "worth remembering for future sessions. The note must cite the ids of turns in the current session that "
        "show it. Notes written here are checked against the transcript later."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "one self-contained statement"},
            "entity": {"type": "string", "description": "who or what it is about"},
            "kind": {"type": "string", "enum": NOTE_KINDS},
            "source_turn_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["text", "entity", "kind", "source_turn_ids"],
        "additionalProperties": False,
    },
}

OPEN_THREAD_TOOL = {
    "name": "open_thread",
    "description": (
        "Read the turns of an earlier topic of this chat that is listed but not shown (like T2). Use it when "
        "the message refers to something from that topic. Its turns can then be cited."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"thread": {"type": "string", "description": "the topic's id, like T2"}},
        "required": ["thread"],
        "additionalProperties": False,
    },
}

LOAD_SKILL_TOOL = {
    "name": "load_skill",
    "description": (
        "Read the full instructions of a skill from the skills index. Call it when a listed skill applies to the "
        "user's message, then follow its instructions."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "the skill's name as listed in the index"}},
        "required": ["name"],
        "additionalProperties": False,
    },
}


def skills_index(skills: list) -> str:
    """One line per skill: the only part the model sees until it loads one."""
    return "\n".join(f"- {s.name}: {s.description}" for s in skills)


def skills_in_full(skills: list) -> str:
    """Whole skills, for the frozen instructions: no load_skill round needed."""
    return "\n\n".join(f"### {s.name}\nUse when: {s.description}\n\n{s.body.strip()}" for s in skills)

COMPACT_INSTRUCTIONS = """You compact the earlier part of a live conversation so it can continue within the
context limit. The assistant will read your briefing instead of those turns, so keep everything needed to
continue naturally: what the user is trying to do, decisions made, facts and preferences the user stated,
what the assistant explained, promised or produced, and questions still open. Merge the previous briefing
(if there is one) with the new turns into one briefing; drop small talk and anything superseded later.
Write one point per line. End each line with the ids of the turns it comes from in square brackets, for
example [s1:t4] or [s1:t4, s1:t6]. Stay within the word limit given."""

COMPACT_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}
