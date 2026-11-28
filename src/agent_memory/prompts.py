"""Frozen instructions and output schemas for every model route.

These strings are the first cache breakpoint of each request, so they never
contain anything that varies per user or per call. Following the Anthropic
memory article's finding, they explain what memory is *for* and leave the
judgement of what to save to the model, instead of prescribing fixed rules.

Schemas use plain strings (empty string = none) so they stay within the
structured-output subset and are easy to validate.
"""

from __future__ import annotations

NOTE_KINDS = ["fact", "preference", "event", "plan", "rule"]

MEMORY_PURPOSE = (
    "You maintain long-term memory for an assistant that talks with one user across many sessions. "
    "Memory exists so that in a later session the assistant can answer questions about anything the user "
    "said or did, notice when something has changed, and respect the user's preferences, without rereading "
    "every past conversation. Transcripts are the ground truth; notes are distilled from them and must always "
    "point back to the turns that support them."
)

# ---------------------------------------------------------------------------- light pass: extract + reconcile

EXTRACT_INSTRUCTIONS = MEMORY_PURPOSE + """

You receive one new session (every turn has an id), the session's date, and existing notes that may relate
to it. Decide what a future session would need from this one: facts about the user and the people, places,
projects and things in their life; events and when they happened; plans; preferences and standing
instructions; and things the assistant told the user that the user may come back to. Leave out small talk
and anything that is already captured, unless this session changes or confirms it.

Write each note as one self-contained statement that still makes sense without the transcript: replace
pronouns with names, and turn relative dates ("yesterday", "next Friday") into absolute dates using the
session date. Put a date in event_date when the statement is about something that happens or happened at a
particular time (YYYY-MM-DD, or YYYY-MM if only the month is known).

Express every change as an operation:
- add: a new note.
- supersede: this session updates or contradicts an existing note; give the existing note_id and the new text.
- confirm: this session restates an existing note without changing it.
- retract: this session shows an existing note was wrong and there is nothing to replace it with.
Every operation cites the ids of the turns in THIS session that support it. Use the entity name already used
by existing notes when it is the same entity. Return an empty list if nothing is worth remembering."""

OPERATION_SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["add", "supersede", "confirm", "retract"]},
        "note_id": {"type": "string", "description": "existing note id for supersede/confirm/retract, else empty"},
        "entity": {"type": "string", "description": "who or what the note is about"},
        "kind": {"type": "string", "enum": NOTE_KINDS},
        "text": {"type": "string", "description": "the note, self-contained; empty for confirm/retract"},
        "event_date": {"type": "string", "description": "YYYY-MM-DD or YYYY-MM, or empty"},
        "source_turn_ids": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["op", "note_id", "entity", "kind", "text", "event_date", "source_turn_ids", "reason"],
    "additionalProperties": False,
}

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {"operations": {"type": "array", "items": OPERATION_SCHEMA}},
    "required": ["operations"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------- deep pass: verify

VERIFY_INSTRUCTIONS = MEMORY_PURPOSE + """

You check one memory note against the transcript turns it cites (and the turns around them). A note that is
wrong from the start, or that drifted when it was written, would be trusted by every later session, so be
strict: the note must say only what the transcript supports.
- supported: the transcript supports the note as written.
- corrected: the transcript supports a different version; give the corrected note text (and event_date).
- unsupported: the transcript does not support the note at all."""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "corrected", "unsupported"]},
        "corrected_text": {"type": "string"},
        "event_date": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "corrected_text", "event_date", "reason"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------- deep pass: wiki pages

PAGE_INSTRUCTIONS = MEMORY_PURPOSE + """

Write the memory page for one entity from its notes. The page is what the assistant reads to get the whole
picture of this entity at once, so lead with the current state, then the history in date order. Use only
the notes given. After every statement, cite the note ids it rests on in square brackets, like [N12]. When a
note was superseded, keep its history short ("planned for Feb 28 [N3], moved to Mar 15 [N9]"). Keep the page
under 300 words."""

PAGE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
    "required": ["title", "body"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------- deep pass: injected context

CORE_INSTRUCTIONS = MEMORY_PURPOSE + """

Write the injected context: a short briefing loaded at the start of every session with this user, before
they say anything. It is the only memory the assistant sees without searching, and it costs tokens in every
session, so include only what is useful in most conversations: who the user is, standing preferences and
instructions, the current state of things that are ongoing, and an index of the entities that have memory
pages (so the assistant knows what it can look up). Leave detail to the pages. Cite note ids in square
brackets after each line, like [N4]. Stay within the word limit given."""

CORE_SCHEMA = {
    "type": "object",
    "properties": {"body": {"type": "string"}},
    "required": ["body"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------- answering

ANSWER_INSTRUCTIONS = """You are an assistant with long-term memory of your past conversations with this user.
Memory exists so you can use what the user told you before. It reaches you in two ways: the injected
context (a briefing written between sessions, shown below these instructions) and evidence retrieved for the
current message (transcript turns, each with an id and a date, plus notes and pages distilled from them).

Answer the user's message. Every claim you make about past interactions must be traceable, so list each such
claim separately with the ids of the transcript turns that show it (cite turn ids like "s12:t4", not note ids;
a note's sources tell you which turns to cite). Claims that are not about the past, such as general knowledge
or advice, need no citation and should not be listed.

If the evidence does not show the answer, say you don't know or don't remember instead of guessing, and set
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
