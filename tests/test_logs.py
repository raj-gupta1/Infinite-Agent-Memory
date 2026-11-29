import logging

from agent_memory.config import Settings
from agent_memory.dreaming import Dreamer
from agent_memory.llm import OfflineLLM
from agent_memory.logs import setup_logging

import pytest


@pytest.fixture(autouse=True)
def restore_logging():
    """setup_logging changes process-wide loggers; put them back for the other tests."""
    yield
    for name in ("agent_memory", "uvicorn.error"):
        logger = logging.getLogger(name)
        for h in [h for h in logger.handlers if getattr(h, "_agent_memory_handler", False)]:
            logger.removeHandler(h)
            h.close()
    logging.getLogger("agent_memory").propagate = True
    logging.getLogger("agent_memory").setLevel(logging.NOTSET)


def _flush():
    for h in logging.getLogger("agent_memory").handlers:
        h.flush()


def test_logs_go_to_the_file_once(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MEMORY_LOG_DIR", str(tmp_path / "logs"))
    path = setup_logging(stderr=False)
    setup_logging(stderr=False)  # a second call replaces, never duplicates
    logging.getLogger("agent_memory.test").info("hello")
    _flush()
    assert path == tmp_path / "logs" / "agent-memory.log"
    assert path.read_text().count("agent_memory.test: hello") == 1
    ours = [h for h in logging.getLogger("agent_memory").handlers if getattr(h, "_agent_memory_handler", False)]
    assert len(ours) == 1


def test_each_dreaming_run_logs_one_summary_line(demo_store, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MEMORY_LOG_DIR", str(tmp_path / "logs"))
    path = setup_logging(stderr=False)
    stats = Dreamer(demo_store, OfflineLLM(), Settings(llm="offline")).light_pass("alice")
    _flush()
    lines = [line for line in path.read_text().splitlines() if "dream run" in line]
    assert len(lines) == 1 and stats.run_id in lines[0] and '"inputs_processed": 3' in lines[0]


def test_log_dir_none_means_no_file(monkeypatch):
    monkeypatch.setenv("AGENT_MEMORY_LOG_DIR", "none")
    assert setup_logging(stderr=False) is None


def test_failed_background_jobs_are_logged_with_traceback(tmp_path, monkeypatch):
    import time

    from agent_memory.api.runtime import Runtime

    monkeypatch.setenv("AGENT_MEMORY_LOG_DIR", str(tmp_path / "logs"))
    path = setup_logging(stderr=False)
    runtime = Runtime(Settings(llm="offline", db_path=tmp_path / "m.db"))

    def boom(report):
        raise RuntimeError("disk full")

    job = runtime.jobs.submit_task("eval", "*", boom)
    for _ in range(100):
        if runtime.jobs.get(job["id"])["status"] == "failed":
            break
        time.sleep(0.02)
    runtime.close()
    _flush()
    text = path.read_text()
    assert f"job {job['id']} failed: eval" in text and "Traceback" in text and "RuntimeError: disk full" in text
