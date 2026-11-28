from agent_memory.cli import main
from agent_memory.config import Settings, estimate_tokens


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_MEMORY_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("AGENT_MEMORY_LLM", "offline")
    s = Settings.from_env(max_tool_rounds=0)
    assert s.db_path == tmp_path / "m.db"
    assert s.llm == "offline"
    assert s.max_tool_rounds == 0


def test_estimate_tokens_is_conservative():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100


def test_cli_config(capsys):
    assert main(["--llm", "offline", "config"]) == 0
    assert '"llm": "offline"' in capsys.readouterr().out
