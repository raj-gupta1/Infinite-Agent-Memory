from pathlib import Path

import os

import pytest

from agent_memory.ingestion import ingest_sessions, load_sessions
from agent_memory.storage import MemoryStore

EXAMPLE = Path(__file__).parent.parent / "examples" / "sessions.json"


@pytest.fixture(autouse=True, scope="session")
def no_log_files():
    """No test writes to the developer's logs/ folder, including servers that
    module-scoped fixtures start before isolated_env applies."""
    previous = os.environ.get("AGENT_MEMORY_LOG_DIR")
    os.environ["AGENT_MEMORY_LOG_DIR"] = "none"
    yield
    if previous is None:
        os.environ.pop("AGENT_MEMORY_LOG_DIR", None)
    else:
        os.environ["AGENT_MEMORY_LOG_DIR"] = previous


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Tests never read the developer's .env or AGENT_MEMORY_* variables."""
    for key in list(os.environ):
        if key.startswith("AGENT_MEMORY_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("AGENT_MEMORY_DOTENV", "0")
    monkeypatch.setenv("AGENT_MEMORY_LOG_DIR", "none")


@pytest.fixture
def store(tmp_path):
    with MemoryStore(tmp_path / "memory.db") as s:
        yield s


@pytest.fixture
def demo_store(store):
    ingest_sessions(store, load_sessions(EXAMPLE))
    return store


def verdicts(verdict: str = "supported", corrected_text: str = "", event_date: str = "", reason: str = ""):
    """A scripted deep-pass "verify" reply: the same verdict for every note in the batch."""
    return lambda kw: {"verdicts": [{"note_id": n["id"], "verdict": verdict, "corrected_text": corrected_text,
                                     "event_date": event_date, "reason": reason} for n in kw["payload"]["notes"]]}


def blank_pages(kw):
    """A scripted deep-pass "page" reply: an empty page for every entity in the batch."""
    return {"pages": [{"entity": e["entity"], "title": "", "body": ""} for e in kw["payload"]["entities"]]}


class ScriptedLLM:
    """Returns canned JSON per route; records what it was asked."""

    def __init__(self, responses: dict):
        from agent_memory.llm import UsageLog

        self.responses = responses
        self.calls = []
        self.usage_log = UsageLog()

    def structured(self, *, route, **kwargs):
        from agent_memory.llm import LLMResult

        self.calls.append((route, kwargs))
        data = self.responses[route]
        data = data(kwargs) if callable(data) else data
        return LLMResult(data=data, usage={}, model="scripted", stop_reason="end_turn")
