"""Command-line entry point: `agent-memory <command>`."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import Settings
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
    return 1


if __name__ == "__main__":
    sys.exit(main())
