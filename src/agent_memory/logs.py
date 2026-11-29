"""Logging: one place to watch what the system does.

Every entry point (CLI commands, `serve`) calls setup_logging() once. Lines go
to stderr and to a rotating file, so a run can be followed live and checked
afterwards:

    tail -f logs/agent-memory.log

What is logged: one summary line per dreaming run, background jobs (start,
finish, failure with traceback), failed model calls in the API, evaluation
progress, and the server's own errors. Never prompts, answers or keys: only
ids, counts and error messages. Provider errors can echo a (masked) key back,
so every line is passed through redact() before it is written.

    AGENT_MEMORY_LOG_DIR    folder for agent-memory.log (default: logs; "none" = stderr only)
    AGENT_MEMORY_LOG_LEVEL  DEBUG, INFO (default), WARNING, ...
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import re
import sys
from pathlib import Path

LOG_FILE = "agent-memory.log"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_MARK = "_agent_memory_handler"  # tags our handlers so setup is idempotent

# Logs and run folders are committed to git, so key-like strings never reach them. Provider errors can echo a
# masked key back, e.g. OpenAI's 401 "Incorrect API key provided: sk-proj-***abcd".
_KEY_LIKE = re.compile(r"\bsk-[A-Za-z0-9_*\-]{8,}")


def redact(text: str) -> str:
    """Replace API-key-like strings (sk-..., including masked ones) before anything is written."""
    return _KEY_LIKE.sub("sk-[redacted]", text)


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def log_path() -> Path | None:
    folder = os.environ.get("AGENT_MEMORY_LOG_DIR", "logs").strip()
    return None if folder.lower() in ("", "none", "off", "0") else Path(folder) / LOG_FILE


def setup_logging(*, stderr: bool = True) -> Path | None:
    """Attach the stderr and file handlers to the agent_memory logger (and uvicorn's
    error logger, for server failures). Safe to call more than once."""
    level = getattr(logging, os.environ.get("AGENT_MEMORY_LOG_LEVEL", "INFO").upper(), logging.INFO)
    ours = logging.getLogger("agent_memory")
    ours.setLevel(level)
    ours.propagate = False
    formatter = RedactingFormatter(FORMAT)
    path = log_path()
    handlers: list[logging.Handler] = []
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(path, maxBytes=5_000_000, backupCount=5, encoding="utf-8"))
    if stderr:
        handlers.append(logging.StreamHandler(sys.stderr))
    for logger in (ours, logging.getLogger("uvicorn.error")):
        for old in [h for h in logger.handlers if getattr(h, _MARK, False)]:
            logger.removeHandler(old)
            old.close()
        for handler in handlers:
            if logger.name.startswith("uvicorn") and isinstance(handler, logging.StreamHandler) \
                    and not isinstance(handler, logging.FileHandler):
                continue  # uvicorn prints its own errors to the terminal already
            handler.setFormatter(formatter)
            setattr(handler, _MARK, True)
            logger.addHandler(handler)
    return path
