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

Answer the user's message. Every claim you make about past interactions must be traceable, so list each such
claim separately with the ids of the transcript turns that show it (cite turn ids like "s12:t4", not note or
relation ids; their sources tell you which turns to cite). Claims that are not about the past, such as general knowledge
or advice, need no citation and should not be listed.

Skills are procedures for kinds of requests. The skills index lists them by name with when to use each; when
one applies, call load_skill to read it before answering, and follow it. If the evidence does not show the
answer, say you don't know or don't remember instead of guessing, and set
abstain to true. When something changed over time, give the latest state unless the question asks about the
past, and use the turn dates to reason about when things happened. If the evidence looks incomplete, you may
call memory_search with a different query before answering."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "the reply the user sees"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "one factual statement about past interactions"},
                    "turn_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "turn_ids"],
                "additionalProperties": False,
            },
        },
        "abstain": {"type": "boolean", "description": "true when memory does not contain the answer"},
    },
    "required": ["answer", "claims", "abstain"],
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
