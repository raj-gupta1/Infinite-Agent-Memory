"""SQLite connection, pragmas and transactions shared by every repository."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 10


def now_iso() -> str:
    """UTC timestamp with microseconds (bookkeeping order must not tie)."""
    return datetime.now(timezone.utc).isoformat()


class ConflictError(RuntimeError):
    """A write would overwrite data that changed underneath it."""


class Database:
    """One SQLite connection. Use one per unit of work (a request, a worker),
    never from two threads at once; WAL mode lets readers run alongside the
    single writer, and busy_timeout makes concurrent writers wait for each
    other instead of failing.

    The connection may move between threads (check_same_thread=False): the
    HTTP API opens it in one thread-pool thread and FastAPI may run the
    endpoint in another, one after the other. Concurrent use is still
    forbidden, which is why parallel steps keep database work on the calling
    thread (see concurrency.parallel_map)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        memory = str(self.path) == ":memory:"
        if not memory:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=30.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 30000")
        if not memory:
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA synchronous = NORMAL")  # safe with WAL, much faster commits
        self._depth = 0

    def execute(self, sql: str, params: object = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)  # type: ignore[arg-type]

    def executemany(self, sql: str, rows: object) -> sqlite3.Cursor:
        return self.conn.executemany(sql, rows)  # type: ignore[arg-type]

    def executescript(self, sql: str) -> None:
        self.conn.executescript(sql)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Atomic write block. BEGIN IMMEDIATE takes the write lock up front,
        so writers serialise instead of interleaving. Nested blocks join the
        outer transaction."""
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        self.conn.execute("BEGIN IMMEDIATE")
        self._depth = 1
        try:
            yield
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")
        finally:
            self._depth = 0

    def close(self) -> None:
        self.conn.close()
