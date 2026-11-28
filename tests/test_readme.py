"""The README's Python API example, run offline so it cannot go stale."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_readme_python_example_runs(tmp_path, monkeypatch):
    readme = (ROOT / "README.md").read_text()
    code = re.search(r"## Python API.*?```python\n(.*?)```", readme, re.S).group(1)
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("AGENT_MEMORY_LLM", "offline")
    monkeypatch.setenv("AGENT_MEMORY_DB", str(tmp_path / "readme.db"))
    namespace: dict = {}
    exec(compile(code, "README.md", "exec"), namespace)  # noqa: S102 - our own documentation
