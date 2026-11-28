"""Command-line entry point: `agent-memory <command>`."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .agent import MemoryAgent
from .config import Settings
from .dreaming import Dreamer
from .embeddings import VectorIndex, make_embedder
from .llm import make_llm
from .ingest import ingest_sessions, load_sessions, log_turn
from .models import Answer, Session
from .store import MemoryStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-memory", description=__doc__)
    parser.add_argument("--version", action="version", version=f"agent-memory {__version__}")
    parser.add_argument("--db", help="path to the memory database (default: $AGENT_MEMORY_DB or .memory/memory.db)")
    parser.add_argument("--llm", choices=["openai", "anthropic", "offline"], help="model backend (default: openai)")
    parser.add_argument("--retrieval", choices=["hybrid", "bm25", "vector"], help="retrieval mode (default: hybrid)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("config", help="print the resolved configuration")

    p = sub.add_parser("ingest", help="load sessions (JSON or JSONL) into the transcript layer")
    p.add_argument("path")

    p = sub.add_parser("stats", help="count what memory holds")
    p.add_argument("--user", help="limit to one user")

    p = sub.add_parser("dream", help="run the Dreaming agent for a user")
    p.add_argument("--user", required=True)
    p.add_argument("--light-only", action="store_true", help="extract notes only; skip verify, pages and core")

    p = sub.add_parser("index", help="embed a user's turns, notes and pages for vector search (incremental)")
    p.add_argument("--user", help="one user (default: every user)")

    p = sub.add_parser("notes", help="list a user's memory notes")
    p.add_argument("--user", required=True)
    p.add_argument("--all", action="store_true", help="include superseded and retracted notes")

    p = sub.add_parser("note", help="show one note, its sources and its version history")
    p.add_argument("note_id")

    p = sub.add_parser("core", help="show a user's injected context")
    p.add_argument("--user", required=True)

    p = sub.add_parser("pages", help="show a user's wiki pages")
    p.add_argument("--user", required=True)

    p = sub.add_parser("ask", help="answer one question from memory, with citations")
    p.add_argument("--user", required=True)
    p.add_argument("question")
    p.add_argument("--now", help="current date to reason with (ISO 8601; default: today)")
    p.add_argument("--json", action="store_true", help="print the full answer record")

    p = sub.add_parser("chat", help="a live session: memory is used, every turn is logged, dreaming runs at the end")
    p.add_argument("--user", required=True)
    p.add_argument("--session", help="session id (default: chat-<timestamp>)")
    p.add_argument("--message", action="append", help="send this message instead of reading stdin (repeatable)")
    p.add_argument("--dream", choices=["none", "light", "deep"], default="light", help="dreaming to run when the session ends")

    p = sub.add_parser("trace", help="show an answer's claims and the source turns behind each one")
    p.add_argument("answer_id", nargs="?", help="answer id like A3 (default: the latest)")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    return Settings.from_env(db_path=args.db, llm=args.llm, retrieval=args.retrieval)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings_from_args(args)
    if args.command == "config":
        print(json.dumps(settings.to_dict(), indent=2))
        return 0
    with MemoryStore(settings.db_path) as store:
        if args.command == "ingest":
            report = ingest_sessions(store, load_sessions(args.path))
            print(json.dumps(report.as_dict(), indent=2))
            return 0
        if args.command == "stats":
            users = [args.user] if args.user else store.list_users()
            out = {u: {t: store.count(t, u) for t in ("sessions", "turns", "notes", "pages", "answers")} for u in users}
            print(json.dumps(out, indent=2))
            return 0
        if args.command == "dream":
            llm = make_llm(settings)
            dreamer = Dreamer(store, llm, settings)
            runs = [dreamer.light_pass(args.user)] if args.light_only else dreamer.run(args.user)
            out = {"runs": [r.as_dict() for r in runs], "usage": llm.usage_log.as_dict()}
            embedder = make_embedder(settings)
            if embedder is not None:  # keep vector search current with the new notes and pages
                out["indexed"] = VectorIndex(store, embedder).sync(args.user)
                out["embedding_usage"] = embedder.usage
            print(json.dumps(out, indent=2))
            return 0
        if args.command == "index":
            embedder = make_embedder(settings)
            if embedder is None:
                print("vector search is off (retrieval=bm25 or embedder=none)", file=sys.stderr)
                return 1
            index = VectorIndex(store, embedder)
            users = [args.user] if args.user else store.list_users()
            out = {"model": embedder.model, "indexed": {u: index.sync(u) for u in users}, "embedding_usage": embedder.usage}
            print(json.dumps(out, indent=2))
            return 0
        if args.command == "notes":
            for n in store.notes_for_user(args.user, status=None if args.all else "active"):
                flags = "" if n.status == "active" else f" [{n.status}]"
                date = f" ({n.event_date})" if n.event_date else ""
                print(f"{n.id:>6}  {n.entity}: {n.text}{date}{flags}  <- {', '.join(n.source_turn_ids)}")
            return 0
        if args.command == "note":
            note = store.get_note(args.note_id)
            if note is None:
                print(f"no note {args.note_id}", file=sys.stderr)
                return 1
            print(note.model_dump_json(indent=2))
            print("\nSource turns:")
            for t in store.get_turns(note.source_turn_ids):
                print(f"  [{t.id}] {t.role} ({t.ts}): {t.content}")
            print("\nHistory:")
            for h in store.note_history(note.id):
                print(f"  v{h['version']} {h['op']} by {h['run_id']} at {h['at']}: {h['note']['text']} [{h['note']['status']}]")
            return 0
        if args.command == "core":
            core = store.get_core(args.user)
            print(f"(version {core.version}, run {core.run_id})\n{core.body}" if core else "(no injected context yet)")
            return 0
        if args.command == "pages":
            for page in store.pages_for_user(args.user):
                print(f"## {page.title}  ({page.id}, v{page.version})\n{page.body}\n")
            return 0
        if args.command == "ask":
            agent = MemoryAgent(store, make_llm(settings), settings)
            answer = agent.answer(args.user, args.question, now=args.now)
            print(answer.model_dump_json(indent=2) if args.json else render_answer(answer))
            return 0
        if args.command == "chat":
            return run_chat(store, settings, args)
        if args.command == "trace":
            answer_id = args.answer_id or store.latest_answer_id()
            record = store.get_answer(answer_id) if answer_id else None
            if record is None:
                print("no such answer", file=sys.stderr)
                return 1
            print(render_trace(store, record))
            return 0
    return 1


def render_answer(answer: Answer) -> str:
    lines = [answer.answer, ""]
    for i, claim in enumerate(answer.claims, 1):
        lines.append(f"  [{i}] {claim.text}  <- {', '.join(claim.turn_ids)}")
    if answer.rejected_claims:
        lines.append(f"  ({len(answer.rejected_claims)} claim(s) removed: no supporting turn in memory)")
    lines.append(f"  answer id: {answer.id}  (agent-memory trace {answer.id})")
    return "\n".join(lines)


def render_trace(store: MemoryStore, record: dict) -> str:
    out = [f"Answer {record['id']} for {record['user_id']} at {record['asked_at']}",
           f"Q: {record['question']}", f"A: {record['answer']}", ""]
    if record.get("model_answer") and record["model_answer"] != record["answer"]:
        out += [f"Model's original answer (before provenance check): {record['model_answer']}", ""]
    support = record.get("claim_support") or []
    for i, claim in enumerate(record.get("claims", [])):
        score = f" (lexical support {support[i]})" if i < len(support) else ""
        out.append(f"Claim {i + 1}: {claim['text']}{score}")
        for turn in store.get_turns(claim["turn_ids"]):
            session = store.get_session(turn.session_id)
            when = turn.ts or (session.started_at if session else None) or "date unknown"
            out.append(f"    [{turn.id}] session {turn.session_id}, {when}, {turn.role}: {turn.content}")
        notes = store.notes_from_turns(claim["turn_ids"])
        if notes:
            out.append("    notes from these turns: " + "; ".join(f"{n.id} ({n.status}) {n.text}" for n in notes))
    for claim in record.get("rejected_claims", []):
        out.append(f"Removed claim (no supporting turn): {claim['text']}  cited {claim['turn_ids'] or 'nothing'}")
    out += ["", f"Evidence shown to the model: {len(record.get('evidence_turn_ids', []))} turns, "
                f"{len(record.get('evidence_note_ids', []))} notes; injected context version {record.get('core_version')}"]
    for call in record.get("tool_calls", []):
        out.append(f"Tool call: {call}")
    return "\n".join(out)


def run_chat(store: MemoryStore, settings: Settings, args: argparse.Namespace) -> int:
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).replace(microsecond=0)
    session = Session(id=args.session or f"chat-{now.strftime('%Y%m%dT%H%M%S')}", user_id=args.user, started_at=now.isoformat())
    llm = make_llm(settings)
    agent = MemoryAgent(store, llm, settings)
    history = store.session_turns(session.id) if store.get_session(session.id) else []
    messages = iter(args.message) if args.message else None
    print(f"session {session.id} (user {args.user}); type 'exit' to end")
    while True:
        if messages is not None:
            text = next(messages, None)
            if text is None:
                break
            print(f"you> {text}")
        else:
            try:
                text = input("you> ")
            except EOFError:
                break
        if text.strip().lower() in {"exit", "quit"}:
            break
        if not text.strip():
            continue
        user_turn = log_turn(store, session, "user", text)
        answer = agent.answer(args.user, text, now=session.started_at, history=history, current_turn=user_turn)
        print("agent> " + render_answer(answer).replace("\n", "\n       "))
        reply_turn = log_turn(store, session, "assistant", answer.answer)
        history += [user_turn, reply_turn]
    if history and args.dream != "none":
        dreamer = Dreamer(store, llm, settings)
        runs = [dreamer.light_pass(args.user, session_ids=[session.id])]
        if args.dream == "deep":
            runs.append(dreamer.deep_pass(args.user))
        summary = ", ".join(f"{r.kind}: +{r.added} notes, {r.superseded} superseded, {r.pages} pages" for r in runs)
        print(f"session ended; dreaming ran ({summary})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
