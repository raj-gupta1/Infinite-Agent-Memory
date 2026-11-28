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


def test_claude_without_an_openai_key_uses_the_local_embedder(monkeypatch):
    from agent_memory.config import Settings

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = Settings(llm="anthropic")
    assert s.resolved_embedder() == "offline" and s.missing_credentials() == ["ANTHROPIC_API_KEY"]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert Settings(llm="anthropic").resolved_embedder() == "openai"
    assert Settings(llm="anthropic", embedder="none").resolved_embedder() == "none"
