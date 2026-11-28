"""Command-line entry point: `agent-memory <command>`."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import Settings
from .dreaming import Dreamer
from .llm import make_llm
from .ingest import ingest_sessions, load_sessions
from .store import MemoryStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-memory", description=__doc__)
    parser.add_argument("--version", action="version", version=f"agent-memory {__version__}")
    parser.add_argument("--db", help="path to the memory database (default: $AGENT_MEMORY_DB or .memory/memory.db)")
    parser.add_argument("--llm", choices=["anthropic", "offline"], help="model backend (default: anthropic)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("config", help="print the resolved configuration")

    p = sub.add_parser("ingest", help="load sessions (JSON or JSONL) into the transcript layer")
    p.add_argument("path")

    p = sub.add_parser("stats", help="count what memory holds")
    p.add_argument("--user", help="limit to one user")

    p = sub.add_parser("dream", help="run the Dreaming agent for a user")
    p.add_argument("--user", required=True)
    p.add_argument("--light-only", action="store_true", help="extract notes only; skip verify, pages and core")

    p = sub.add_parser("notes", help="list a user's memory notes")
    p.add_argument("--user", required=True)
    p.add_argument("--all", action="store_true", help="include superseded and retracted notes")

    p = sub.add_parser("note", help="show one note, its sources and its version history")
    p.add_argument("note_id")

    p = sub.add_parser("core", help="show a user's injected context")
    p.add_argument("--user", required=True)

    p = sub.add_parser("pages", help="show a user's wiki pages")
    p.add_argument("--user", required=True)
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    return Settings.from_env(db_path=args.db, llm=args.llm)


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
            print(json.dumps({"runs": [r.as_dict() for r in runs], "usage": llm.usage_log.as_dict()}, indent=2))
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
    return 1


if __name__ == "__main__":
    sys.exit(main())
