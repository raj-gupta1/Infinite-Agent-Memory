"""Browser tests of the web console: a real server (offline model) and headless Chromium.

They pin down what each profile shows and the main flows, so a change to the
console cannot quietly break them again.

    uv run --group ui playwright install chromium     # once
    uv run --group ui pytest tests/test_console_ui.py

Skipped when Playwright or its browser is not installed. PLAYWRIGHT_CHROMIUM_EXECUTABLE
can point at a Chromium binary to use instead of Playwright's own.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

import uvicorn  # noqa: E402

from agent_memory.api import create_app  # noqa: E402
from agent_memory.api.runtime import Runtime  # noqa: E402
from agent_memory.config import Settings  # noqa: E402
from agent_memory.eval import dataset as ds  # noqa: E402

from test_eval import tiny_dataset  # noqa: E402

ROOT = Path(__file__).parent.parent

# What each profile must show: the single source of truth is PROFILE_PAGES in ui/app.js.
YOU_NAV = ["Memory", "Dreaming", "Data", "Evaluation"]
DEMO_NAV = ["Guided demo", "How it works", "Memory", "Dreaming", "Data", "Evaluation"]
YOU_VIEWS = {"chat", "memory", "dreaming", "data", "eval"}
DEMO_VIEWS = {"demo", "how", "eval", "memory", "dreaming", "data"}


# ---------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """A server on a free port: offline model, its own database, a tiny benchmark, two eval configs."""
    tmp = tmp_path_factory.mktemp("console")
    data = tmp / "data"
    data.mkdir()
    (data / "tiny.json").write_text(json.dumps(tiny_dataset()))
    evals = tmp / "evals"
    evals.mkdir()
    (evals / "practice.toml").write_text(f'# A free practice run\nname = "practice"\ndataset = "tiny"\ndata_dir = "{data}"\n'
                                         'n = 0\nllm = "offline"\nsystems = ["no-memory", "ours"]\n')
    (evals / "real.toml").write_text(f'# A real run\nname = "real"\ndataset = "tiny"\ndata_dir = "{data}"\nllm = "openai"\nsystems = ["ours"]\n')
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings = Settings(llm="offline", db_path=tmp / "console.db", skills_dir=ROOT / "skills")
    server = uvicorn.Server(uvicorn.Config(create_app(runtime=Runtime(settings)), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield {"base": f"http://127.0.0.1:{port}/ui/", "evals": evals, "runs": tmp / "runs", "data": data,
           "db": settings.db_path}
    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture(autouse=True)
def eval_dirs(isolated_env, monkeypatch, site):
    """The server reads these per request; the tiny benchmark is registered like a real one."""
    monkeypatch.setenv("AGENT_MEMORY_EVALS_DIR", str(site["evals"]))
    monkeypatch.setenv("AGENT_MEMORY_RUNS_DIR", str(site["runs"]))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = site["data"] / "tiny.json"
    monkeypatch.setitem(ds.FILES, "tiny", ("tiny.json", ds.sha256(path), path.stat().st_size))


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        exe = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
        try:
            b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        except Exception as exc:  # no browser installed
            pytest.skip(f"no Chromium for Playwright: {exc}")
        yield b
        b.close()


def open_page(browser, site, profile="me", path=""):
    """A fresh browser context with the profile preselected; collects page errors."""
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    context.add_init_script(f"localStorage.setItem('am.user', '{profile}'); localStorage.setItem('am.hideOffline', '1');")
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.on("console", lambda m: page.errors.append(m.text) if m.type == "error" and "404" not in m.text else None)
    page.goto(site["base"] + path)
    page.wait_for_selector("#profile-button .who")
    page.wait_for_timeout(400)
    return page


def nav(page) -> list[str]:
    return page.eval_on_selector_all(".side-link:not([hidden])", "e => e.map(x => x.textContent.trim())")


def current_view(page) -> str:
    return page.evaluate("[...document.querySelectorAll('.view')].find(v => !v.hidden).id.replace('view-', '')")


def switch_profile(page, label):
    page.click("#profile-button")
    page.locator(".pm-item", has_text=label).click()
    page.wait_for_timeout(500)


def done(page):
    assert page.errors == []
    page.context.close()


# ---------------------------------------------------------------------------- what each profile shows

@pytest.mark.parametrize("path", ["", "#/chat", "#/memory", "#/dreaming", "#/data", "#/eval", "#/how", "#/demo", "#/nope"])
def test_your_profile_shows_only_your_pages(browser, site, path):
    page = open_page(browser, site, "me", path)
    for _ in range(2):  # as opened, and after a reload
        assert nav(page) == YOU_NAV
        assert page.is_visible("#new-chat") and page.is_visible("#chat-list")
        assert current_view(page) in YOU_VIEWS
        assert not page.is_visible("#profile-tag")
        page.reload()
        page.wait_for_selector("#profile-button .who")
        page.wait_for_timeout(400)
    if path in ("#/demo", "#/how", "#/nope", "", "#/chat"):
        assert current_view(page) == "chat" and page.is_visible(".hero")
    done(page)


@pytest.mark.parametrize("path", ["", "#/chat", "#/chat/some-chat", "#/doc/x", "#/memory", "#/eval", "#/how", "#/demo", "#/nope"])
def test_demo_profile_shows_only_demo_pages_and_no_chats(browser, site, path):
    page = open_page(browser, site, "demo", path)
    for _ in range(2):
        assert nav(page) == DEMO_NAV
        assert not page.is_visible("#new-chat") and not page.is_visible("#chat-list")
        assert current_view(page) in DEMO_VIEWS
        assert page.is_visible("#profile-tag")
        page.reload()
        page.wait_for_selector("#profile-button .who")
        page.wait_for_timeout(400)
    if path in ("", "#/chat", "#/chat/some-chat", "#/doc/x", "#/demo", "#/nope"):
        assert current_view(page) == "demo"
    done(page)


def test_switching_profiles_back_and_forth(browser, site):
    page = open_page(browser, site, "me", "#/memory")
    for _ in range(3):
        switch_profile(page, "Demo")
        assert nav(page) == DEMO_NAV and current_view(page) == "demo" and not page.is_visible("#new-chat")
        switch_profile(page, "You")
        assert nav(page) == YOU_NAV and current_view(page) == "chat" and page.is_visible(".hero")
        assert not page.is_visible("#view-demo")
    done(page)


# ---------------------------------------------------------------------------- your profile

def test_chat_answers_remembers_and_reopens(browser, site):
    page = open_page(browser, site, "me")
    page.fill("#message-input", "My dentist appointment is on 3 December at 10am.")
    page.keyboard.press("Enter")
    # batched saving: one exchange is not saved yet; Save now saves it
    page.wait_for_selector("#messages .pill.mem-pending", timeout=30000)
    assert "1 exchange not saved to memory yet" in page.inner_text("#messages .pill.mem-pending")
    page.click("#messages .save-now")
    page.wait_for_function("document.querySelector('#messages .pill.mem') && !document.querySelector('#messages .pill.mem .spinner')", timeout=30000)
    assert page.is_visible("#messages .turn.user") and "Remembered" in page.inner_text("#messages .pill.mem")
    assert not page.is_visible("#messages .mem-pending")
    if not page.is_visible("#drawer"):
        page.click("#toggle-pipeline")
    states = page.eval_on_selector_all("#pipeline .pcard", "e => e.map(x => x.className.split(' ')[1])")
    assert len(states) == 11 and "idle" not in states and "active" not in states  # Log, Topic, ... Answer, Save
    chat_url = page.url
    assert "#/chat/chat-" in chat_url
    page.goto(chat_url)
    page.reload()
    page.wait_for_selector("#messages .turn.user", timeout=10000)
    assert page.inner_text("#chat-list").count("dentist") >= 1
    done(page)


def test_every_reply_shows_its_calls_and_tokens(browser, site):
    """The call meter: a pill under the reply with the number of model calls, a per-step
    breakdown on click, the memory update's own count, and the same pill after a reopen."""
    page = open_page(browser, site, "me")
    page.fill("#message-input", "We are moving to Bangalore in March.")
    page.keyboard.press("Enter")
    page.wait_for_selector("#messages .save-now", timeout=30000)
    page.click("#messages .save-now")
    page.wait_for_function("document.querySelector('#messages .pill.mem') && !document.querySelector('#messages .pill.mem .spinner')", timeout=30000)
    pill = page.inner_text("#messages .meter-pill")
    assert "call" in pill and "offline" in pill  # offline backend: calls but no tokens
    assert not page.is_visible("#messages .meter-list")
    page.click("#messages .meter-pill")
    steps = page.eval_on_selector_all("#messages .meter-list tbody tr td:first-child", "e => e.map(x => x.textContent)")
    assert "Answer" in steps
    assert "call" in page.inner_text("#messages .pill.mem")  # what the memory update cost
    page.reload()
    page.wait_for_selector("#messages .meter-pill", timeout=10000)
    assert page.inner_text("#messages .meter-pill") == pill
    done(page)


def test_idle_chat_warns_that_the_prompt_cache_expired(browser, site):
    """Like Claude Code: after the prompt cache's lifetime without a message, the chat says so
    and how many tokens the next message will re-cache. Sending a message clears it."""
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    context.add_init_script("localStorage.setItem('am.user', 'me'); localStorage.setItem('am.hideOffline', '1');")
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.clock.install()
    page.goto(site["base"])
    page.wait_for_selector("#profile-button .who")
    page.fill("#message-input", "Remind me that the plumber comes on Tuesday.")
    page.keyboard.press("Enter")
    page.wait_for_selector("#messages .pill.mem-pending", timeout=30000)
    page.wait_for_selector("#context-meter:not([hidden])")  # the chat's state has loaded after the reply
    assert not page.is_visible("#idle-notice")
    page.clock.fast_forward("02:10:00")  # 2 h 10 min without a message
    page.clock.run_for(31000)  # the notice is re-checked every 30 s
    page.wait_for_selector("#idle-notice:not([hidden])", timeout=5000)
    text = page.inner_text("#idle-notice")
    assert text.startswith("Idle 2h 10m. The prompt cache has likely expired") and "re-cache about" in text
    done(page)


def test_dreaming_shows_a_deep_pass_waiting_for_the_batch_api(browser, site):
    """A scheduled deep pass sent to the Batch API is visible until its results are applied."""
    from agent_memory.storage import MemoryStore

    with MemoryStore(site["db"]) as store:
        store.batches.add("batch_ui_test", "me", "verify", {"verify-0": {"N1": 1, "N2": 1}, "verify-1": {"N3": 1}})
    page = open_page(browser, site, path="#/dreaming")
    note = page.wait_for_selector(".batch-note[data-batch='submitted']", timeout=10000)
    text = note.inner_text()
    assert "Deep pass sent to the Batch API" in text and "3 notes to verify" in text
    with MemoryStore(site["db"]) as store:
        store.batches.finish("batch_ui_test", "failed", "expired with no results")
    page.reload()
    note = page.wait_for_selector(".batch-note[data-batch='failed']", timeout=10000)
    assert "Last batch: failed" in note.inner_text() and "expired with no results" in note.inner_text()
    done(page)


def test_a_long_chat_marks_where_the_topic_changes(browser, site):
    """Once a chat is long, a message on another topic starts a thread: the chat shows a divider
    there, live and after reopening, and the pipeline has a Topic stage. Each topic is compacted
    on its own, so a reopened chat shows one compaction divider per topic."""
    trip = ("We are planning a Goa beach trip in December with flights from Pune, a hotel near the beach "
            "with a pool, and a day on a boat to see dolphins. ") * 30
    page = open_page(browser, site)
    for i in range(3):
        page.fill("#message-input", f"Trip detail {i}: {trip}")
        page.keyboard.press("Enter")
        page.wait_for_function(f"document.querySelectorAll('#messages .meter-pill').length >= {i + 1}", timeout=30000)
    assert page.locator(".topic-divider").count() == 0
    page.fill("#message-input", "My Python script crashes with an ImportError traceback for the requests module.")
    page.keyboard.press("Enter")
    divider = page.wait_for_selector(".topic-divider[data-thread='T2']", timeout=30000)
    assert divider.inner_text().startswith("New topic T2 · ")
    if not page.is_visible("#drawer"):
        page.click("#toggle-pipeline")
    assert "Topic" in page.eval_on_selector_all("#pipeline .pcard", "e => e.map(x => x.textContent)")[1]
    page.reload()
    page.wait_for_selector("#messages .bot-turn", timeout=15000)
    page.wait_for_selector(".topic-divider[data-thread='T2']", timeout=15000)
    assert page.locator(".topic-divider").count() == 1
    from agent_memory.storage import MemoryStore
    # each topic is compacted on its own: after reopening, one divider per topic's summary
    with MemoryStore(site["db"]) as store:
        (sid,) = [r[0] for r in store.db.execute("SELECT session_id FROM threads GROUP BY session_id HAVING COUNT(*) = 2")]
        turns = store.transcripts.session_turns(sid)
        of_turn = store.threads.of_turns(sid, turns)
        for num in (1, 2):
            first = next(t for t in turns if of_turn.get(t.id) == num and t.role == "assistant")
            store.compactions.save(sid, first.idx, f"- summary of topic {num}", [first.id], thread=num)
    page.reload()
    page.wait_for_selector("#messages .bot-turn", timeout=15000)
    one = page.wait_for_selector(".compact-divider[data-thread='T1']", timeout=15000)
    assert one.inner_text().startswith("Topic T1 compacted")
    assert page.locator(".compact-divider[data-thread='T2']").count() == 1
    assert "T2" in page.get_attribute("#context-meter", "title")
    done(page)


def test_add_to_memory_in_your_profile_has_no_samples(browser, site):
    page = open_page(browser, site, "me")
    page.click("#add-memory")
    page.wait_for_selector("#modal:not([hidden])")
    assert page.eval_on_selector_all("#modal .btn.ghost.small", "e => e.length") == 0
    page.fill("#modal textarea", "My manager is Rohan Mehta.\n\nWe ship every second Thursday.")
    page.click("#modal .btn:not(.ghost)")
    page.wait_for_selector("#messages .memory-card", timeout=20000)
    page.fill("#message-input", "Who is my manager?")
    page.keyboard.press("Enter")
    page.wait_for_selector("#messages .bot-tools", timeout=20000)
    assert "Rohan" in page.inner_text("#messages .bot-turn .text")
    done(page)


def test_your_evaluation_page_is_results_first_with_real_runs_only(browser, site):
    page = open_page(browser, site, "me", "#/eval")
    page.wait_for_function("document.querySelectorAll('.eval-run select option').length > 0")
    order = page.eval_on_selector_all("#view-eval .page-inner > *", "e => e.map(x => x.className || x.tagName)")
    assert order[0] == "row" and order[-1].startswith("card eval-run")
    assert page.query_selector(".eval-method") is None and page.query_selector("#view-eval .page-intro") is None
    assert page.eval_on_selector_all(".eval-run select option", "e => e.map(x => x.value)") == ["real"]
    assert "OPENAI_API_KEY is not set" in page.inner_text(".eval-run")
    done(page)


def test_a_run_in_progress_shows_live_scores_and_logs(browser, site):
    """A run started on the command line (only its folder exists) shows live, then says when it stopped."""
    import shutil

    d = site["runs"] / "cli-live"
    (d / "raw").mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"config": {"llm": "openai", "model": "gpt-5.5", "systems": ["no-memory", "ours"]},
                                                 "dataset": {"file": "locomo10.json"}, "question_ids": ["q1", "q2"]}))
    (d / "raw" / "no-memory.jsonl").write_text(json.dumps({"question_id": "q1", "system": "no-memory", "response": "x"}) + "\n")
    (d / "raw" / "ours.jsonl").write_text(json.dumps({"question_id": "q1", "system": "ours", "error": "BadRequestError: 400"}) + "\n")
    (d / "run.log").write_text("2026-11-29T12:00:00+00:00 INFO answering: 2 of 2 questions pending\n")
    (d / "app.log").write_text("2026-11-29 12:00:01 INFO    agent_memory.eval: building dreamed memory for conv-26: 19 sessions\n")
    (d / ".running").write_text(json.dumps({"pid": os.getpid(), "since": "2026-11-29T12:00:00+00:00"}))
    try:
        page = open_page(browser, site, "me", "#/eval")
        page.wait_for_selector(".eval-live table")
        live = page.inner_text(".eval-live")
        assert "Running" in live and "1 / 2" in live and "answering: 2 of 2" in live and "building dreamed memory" in live
        assert "cli-live" in page.inner_text("#view-eval .row select") and "running" in page.inner_text("#view-eval .row select")
        (d / ".running").unlink()  # the process ends without results
        page.wait_for_function("document.querySelector('.eval-live').textContent.includes('Stopped before finishing')", timeout=8000)
        done(page)
    finally:
        shutil.rmtree(d)


def test_sidebar_hides_and_stays_hidden(browser, site):
    page = open_page(browser, site, "me")
    page.click("#close-sidebar")
    assert not page.is_visible("#sidebar") and page.is_visible("#open-sidebar")
    page.reload()
    page.wait_for_timeout(500)
    assert not page.is_visible("#sidebar")
    page.click("#open-sidebar")
    assert page.is_visible("#sidebar")
    done(page)


# ---------------------------------------------------------------------------- demo profile

def test_guided_demo_runs_and_the_ask_box_answers(browser, site):
    page = open_page(browser, site, "demo")
    page.click("text=Run all steps")
    page.wait_for_function("document.querySelectorAll('.demo-step.done').length === 10 || document.querySelector('.demo-step.failed')", timeout=90000)
    assert page.eval_on_selector_all(".demo-step.failed", "e => e.length") == 0
    page.fill(".try-input", "When is the Atlas launch now?")
    page.keyboard.press("Enter")
    page.wait_for_selector(".ask-card .result", timeout=30000)
    assert page.is_visible(".ask-card .bot-tools")
    page.click(".side-link[data-view=how]")
    page.wait_for_selector(".timeline .tl-item", timeout=10000)
    assert page.query_selector(".timeline a[href^='#/chat/']") is None  # no links into chats the demo does not have
    done(page)


def test_the_questions_box_plans_a_partial_run_under_its_own_name(browser, site):
    page = open_page(browser, site, "demo", "#/eval")
    page.wait_for_selector(".eval-run .eval-count")
    page.fill(".eval-run .eval-count", "4")
    page.click("text=Plan and estimate")
    page.wait_for_selector(".eval-run .plan")
    plan = page.inner_text(".eval-run .plan")
    assert "runs/practice-n4" in plan
    done(page)


def test_demo_evaluation_is_a_free_practice_run(browser, site):
    page = open_page(browser, site, "demo", "#/eval")
    page.wait_for_function("document.querySelectorAll('.eval-run select option').length > 0")
    assert page.eval_on_selector_all(".eval-run select option", "e => e.map(x => x.value)") == ["practice"]
    assert page.query_selector(".eval-method") is not None
    page.click(".eval-run button.btn:not(.ghost)")
    page.wait_for_function("document.querySelector('.eval-run').textContent.includes('Done:')", timeout=60000)
    page.wait_for_timeout(1800)
    assert "Accuracy" in page.inner_text("#view-eval")
    done(page)


def test_memory_shows_storylines_across_chats(browser, site):
    """Episodes on the same topic in different chats are linked into one storyline, listed on the
    Memory page with their dates, titles and notes."""
    import urllib.request

    api = site["base"].replace("/ui/", "/v1")

    def post(path, body):
        req = urllib.request.Request(api + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def chat(sid, date, messages):
        return {"session_id": sid, "user_id": "me", "started_at": f"{date}T09:00:00",
                "turns": [t for m in messages for t in ({"role": "user", "content": m}, {"role": "assistant", "content": "Okay."})]}

    post("/ingest", {"sessions": [
        chat("st1", "2026-03-02", ["We are planning a Goa beach trip in December with flights from Pune."]),
        chat("st2", "2026-04-10", ["My Python script crashes with an ImportError traceback for the requests module."]),
        chat("st3", "2026-05-20", ["For the Goa beach trip we booked a hotel near the beach with a pool."])]})
    post("/users/me/dream", {"mode": "deep"})
    page = open_page(browser, site, path="#/memory")
    page.click(".tabs button:has-text('Storylines')")
    trip = page.wait_for_selector(".storyline:has(.episode:has-text('st1 T1'))", timeout=15000)
    episodes = trip.eval_on_selector_all(".episode", "e => e.map(x => x.textContent)")
    # oldest first (the profile's other Goa chats, from earlier tests, may follow)
    assert [e[:10] for e in episodes[:2]] == ["2026-03-02", "2026-05-20"] and "st3 T1" in episodes[1]
    assert "st2" not in trip.inner_text()  # the Python chat is a storyline of its own
    assert trip.query_selector(".chip") is not None  # each episode links its notes
    done(page)
