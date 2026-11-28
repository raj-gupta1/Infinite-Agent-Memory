"""Command-line entry point: `agent-memory <command>`."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-memory", description=__doc__)
    parser.add_argument("--version", action="version", version=f"agent-memory {__version__}")
    parser.add_argument("--db", help="path to the memory database (default: $AGENT_MEMORY_DB or .memory/memory.db)")
    parser.add_argument("--llm", choices=["anthropic", "offline"], help="model backend (default: anthropic)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("config", help="print the resolved configuration")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    return Settings.from_env(db_path=args.db, llm=args.llm)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings_from_args(args)
    if args.command == "config":
        print(json.dumps(settings.to_dict(), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
