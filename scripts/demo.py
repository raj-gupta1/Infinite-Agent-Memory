"""Scripted walkthrough of memory across sessions.

Every step runs `agent-memory` as a separate process on the same database
file, so persistence across restarts is shown, not assumed.

    uv run python scripts/demo.py              # uses the backend in .env (OpenAI by default)
    uv run python scripts/demo.py --offline    # deterministic stub model, no API key needed
    uv run python scripts/demo.py --keep       # keep the demo database afterwards

What it shows:
  1. two sessions, then a restart: facts come back with turn-level citations
  2. a question that needs two hops through the memory graph ("my daughter" -> Priya)
  3. a changed fact: the newer value wins, the old one stays as history
  4. edge case: a question about something never said -> the agent abstains
  5. edge case: forgetting a session removes what was derived from it
  6. deep dreaming: verification, pages, injected context, learned skills
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

USER = "demo-user"


def run(db: Path, offline: bool, *args: str) -> str:
    cmd = [sys.executable, "-m", "agent_memory", "--db", str(db), *(["--llm", "offline"] if offline else []), *args]
    shown = " ".join(a if " " not in a else f'"{a}"' for a in ["agent-memory", *args])
    print(f"\n$ {shown}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    out = (result.stdout + result.stderr).rstrip()
    print("\n".join("  " + line for line in out.splitlines()))
    if result.returncode != 0 and "forget" not in args:
        raise SystemExit(f"command failed with exit code {result.returncode}")
    return out


def step(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use the offline stub model (no API key)")
    parser.add_argument("--keep", action="store_true", help="keep the demo database")
    args = parser.parse_args()

    workdir = Path(tempfile.mkdtemp(prefix="agent-memory-demo-"))
    db = workdir / "memory.db"
    o = args.offline
    print(f"demo database: {db}" + ("  (offline stub model)" if o else ""))
    try:
        step("1. Session one: the user tells the agent a few things (process 1)")
        run(db, o, "chat", "--user", USER, "--session", "day-1",
            "--message", "Hi! My daughter is called Priya, she just turned five.",
            "--message", "I'm vegetarian, so please never suggest recipes with meat.")
        run(db, o, "chat", "--user", USER, "--session", "day-2",
            "--message", "Big news: Priya starts kindergarten in September at Maple Elementary.")

        step("Restart: a brand-new process opens the same file and finds its memory")
        run(db, o, "stats", "--user", USER)
        run(db, o, "notes", "--user", USER)
        run(db, o, "graph", "--user", USER)

        step("2. A later session asks a question that needs two hops (daughter -> Priya -> school)")
        run(db, o, "chat", "--user", USER, "--session", "day-3", "--message", "When does my daughter start school?")
        run(db, o, "trace")

        step("3. A fact changes: the newer value wins, the old one is kept as history")
        run(db, o, "chat", "--user", USER, "--session", "day-4",
            "--message", "Update: Priya's first day of kindergarten moved to August.")
        run(db, o, "ask", "--user", USER, "When does Priya start kindergarten?")
        run(db, o, "notes", "--user", USER, "--all")

        step("4. Edge case: something the user never said -> the agent abstains instead of guessing")
        run(db, o, "ask", "--user", USER, "What is my dog's name?")

        step("5. Edge case: forget a session; everything derived from it goes too")
        run(db, o, "forget", "--user", USER, "--session", "day-1")
        run(db, o, "forget", "--user", USER, "--session", "day-1", "--yes")
        run(db, o, "ask", "--user", USER, "Am I vegetarian?")

        step("6. Deep dreaming: verify notes, build pages, compile injected context, learn skills")
        run(db, o, "dream", "--user", USER)
        run(db, o, "core", "--user", USER)
        run(db, o, "skills", "list", "--user", USER)
    finally:
        if args.keep:
            print(f"\nkept: {db}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
