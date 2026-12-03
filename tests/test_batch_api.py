"""Scheduled deep passes through the Batch API: sent, waited for, collected, and safe when memory moves meanwhile."""

import json
from types import SimpleNamespace

from agent_memory.app import MemorySystem
from agent_memory.config import Settings
from agent_memory.ingestion import SessionInput, ingest_sessions
from agent_memory.llm import BatchRequest, BatchState, LLMResult, OfflineLLM, OpenAILLM

from conftest import ScriptedLLM, blank_pages

SETTINGS = Settings(llm="offline", dream_policy="fixed", dream_every_n=1, deep_batch_api=True, skills=False,
                    retrieval="bm25", concurrency=1)


def _chat(store, session_id="s1", n=3):
    turns = []
    for i in range(n):
        turns += [{"role": "user", "content": f"Remember that project Item{i} is due in week {i}."},
                  {"role": "assistant", "content": "Noted."}]
    ingest_sessions(store, [SessionInput.model_validate({"session_id": session_id, "user_id": "u", "turns": turns})])


def _extract(kw):  # paraphrased notes stay unconfirmed, so the deep pass has work
    return {"operations": [
        {"op": "add", "note_id": "", "entity": f"Item{t['idx'] // 2}", "kind": "plan",
         "text": f"Deliverable {t['id']} has a deadline.", "event_date": "", "source_turn_ids": [t["id"]], "reason": "",
         "relations": []} for t in kw["payload"]["turns"] if t["role"] == "user"]}


class BatchLLM(ScriptedLLM):
    """A scripted model with a batch API that stays pending until the test finishes it."""

    supports_batch = True

    def __init__(self, responses):
        super().__init__(responses)
        self.batches: dict[str, list[BatchRequest]] = {}
        self.states: dict[str, BatchState] = {}

    def submit_batch(self, requests):
        batch_id = f"batch_{len(self.batches) + 1}"
        self.batches[batch_id] = requests
        self.states[batch_id] = BatchState("pending", detail="in_progress")
        return batch_id

    def finish(self, batch_id, verdict="supported"):
        results = {}
        for r in self.batches[batch_id]:
            results[r.custom_id] = LLMResult(data={"verdicts": [
                {"note_id": n["id"], "verdict": verdict, "corrected_text": "", "event_date": "", "reason": ""}
                for n in r.call["payload"]["notes"]]}, usage={"input_tokens": 100, "output_tokens": 10},
                model="scripted (batch)", stop_reason="completed")
        self.states[batch_id] = BatchState("done", results, detail="completed")

    def batch_state(self, batch_id):
        return self.states[batch_id]


def _system(store, llm, **overrides):
    from dataclasses import replace
    return MemorySystem(replace(SETTINGS, **overrides), store=store, llm=llm)


def test_offline_deep_pass_goes_through_the_batch_and_is_collected(store):
    _chat(store)
    llm = ScriptedLLM({"extract": _extract, "page": blank_pages, "core": {"body": ""}})
    system = MemorySystem(SETTINGS, store=store, llm=OfflineLLM())
    system.llm.structured = llm.structured  # scripted extraction, offline batch API
    outcome = system.end_session("u")
    assert outcome.decision.deep and outcome.batch["state"] == "sent"
    assert [r.kind for r in outcome.runs] == ["light"]  # no deep run yet
    assert store.notes.count_unconfirmed("u") == 3
    runs = system.collect_batches("u")
    assert [r.kind for r in runs] == ["deep"] and runs[0].verified == 3
    assert store.notes.count_unconfirmed("u") == 0
    (row,) = store.batches.for_user("u")
    assert row.status == "applied" and row.run_id == runs[0].run_id
    assert store.runs.scheduler_state("u") is not None  # the threshold adapted on collect


def test_one_batch_at_a_time_and_results_are_metered(store):
    _chat(store)
    llm = BatchLLM({"extract": _extract, "page": blank_pages, "core": {"body": ""}})
    system = _system(store, llm)
    first = system.end_session("u")
    assert first.batch["state"] == "sent"
    _chat(store, "s2")
    second = system.end_session("u")
    assert second.batch["state"] == "waiting" and second.batch["id"] == "batch_1"
    assert len(llm.batches) == 1 and system.collect_batches("u") == []  # still pending
    llm.finish("batch_1")
    (deep,) = system.collect_batches("u")
    assert deep.verified == 3 and deep.meter.summary()["requests"] >= 1
    assert "verify" in {c["route"] for c in deep.meter.summary()["calls"]}
    assert not any(route == "verify" for route, _ in llm.calls)  # no direct verify call
    # the next scheduled deep pass sends the second chat's notes
    _chat(store, "s3")
    assert system.end_session("u").batch["state"] == "sent" and len(llm.batches) == 2


def test_a_note_that_changed_meanwhile_is_left_for_later(store):
    _chat(store)
    llm = BatchLLM({"extract": _extract, "page": blank_pages, "core": {"body": ""}})
    system = _system(store, llm)
    system.end_session("u")
    note = store.notes.for_user("u")[0]
    store.notes.update(note.id, expected_version=note.version, op="edit", run_id="test", text="Edited by hand.")
    llm.finish("batch_1", verdict="unsupported")
    (deep,) = system.collect_batches("u")
    assert deep.unsupported == 2 and deep.inputs_expected == 3
    edited = store.notes.get(note.id)
    assert edited.status == "active" and edited.confidence == "unconfirmed"  # checked by a later deep pass


def test_a_failed_batch_leaves_notes_unconfirmed_and_unblocks_the_next(store):
    _chat(store)
    llm = BatchLLM({"extract": _extract, "page": blank_pages, "core": {"body": ""}})
    system = _system(store, llm)
    system.end_session("u")
    llm.states["batch_1"] = BatchState("failed", detail="input file invalid")
    assert system.collect_batches("u") == []
    assert store.batches.get("batch_1").status == "failed"
    assert store.notes.count_unconfirmed("u") == 3
    _chat(store, "s2")
    assert system.end_session("u").batch["state"] == "sent"


def test_without_the_setting_or_batch_support_the_deep_pass_runs_directly(store):
    _chat(store)
    llm = ScriptedLLM({"extract": _extract, "verify": lambda kw: {"verdicts": []}, "page": blank_pages,
                       "core": {"body": ""}})  # no batch API
    outcome = _system(store, llm).end_session("u")
    assert outcome.batch is None and [r.kind for r in outcome.runs] == ["light", "deep"]


def test_forgetting_a_user_removes_their_batches(store):
    _chat(store)
    llm = BatchLLM({"extract": _extract, "page": blank_pages, "core": {"body": ""}})
    _system(store, llm).end_session("u")
    store.forgetting.forget_user("u")
    assert store.batches.for_user("u") == []


# ---------------------------------------------------------------------------- OpenAI Batch API format


class FakeOpenAI:
    def __init__(self, status="completed"):
        self.uploaded = None
        self.deleted = []
        self.status = status
        self.output = ""
        self.files = SimpleNamespace(create=self._upload, content=lambda fid: SimpleNamespace(text=self.output),
                                     delete=lambda fid: self.deleted.append(fid))
        self.batches = SimpleNamespace(create=self._create, retrieve=self._retrieve)

    def _upload(self, file, purpose):
        assert purpose == "batch"
        self.uploaded = file[1].decode()
        return SimpleNamespace(id="file-in")

    def _create(self, **kw):
        assert kw["endpoint"] == "/v1/responses" and kw["completion_window"] == "24h" and kw["input_file_id"] == "file-in"
        return SimpleNamespace(id="batch_abc")

    def _retrieve(self, batch_id):
        return SimpleNamespace(status=self.status, output_file_id="file-out", error_file_id="file-err",
                               input_file_id="file-in", errors=None)


def test_openai_batch_requests_and_results():
    client = FakeOpenAI()
    llm = OpenAILLM(Settings(llm="openai", model="gpt-test"), client=client)
    schema = {"type": "object", "properties": {"verdicts": {"type": "array"}}}
    batch_id = llm.submit_batch([BatchRequest("verify-0", {"route": "verify", "instructions": "Check.", "user_content": "Notes",
                                                           "schema": schema, "effort": "low", "payload": {"x": 1}})])
    assert batch_id == "batch_abc"
    (line,) = [json.loads(x) for x in client.uploaded.splitlines()]
    assert line["custom_id"] == "verify-0" and line["url"] == "/v1/responses" and line["method"] == "POST"
    body = line["body"]
    assert body["model"] == "gpt-test" and body["store"] is False and body["text"]["format"]["name"] == "verify"
    assert body["input"][0] == {"role": "system", "content": "Check."} and "payload" not in json.dumps(body)
    assert "include" not in body  # no tool rounds in a batch

    ok = {"custom_id": "verify-0", "error": None, "response": {"status_code": 200, "body": {
        "status": "completed", "model": "gpt-test", "text": {"format": {"name": "verify"}},
        "output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": '{"verdicts": []}'}]}],
        "usage": {"input_tokens": 1200, "input_tokens_details": {"cached_tokens": 1000}, "output_tokens": 50,
                  "output_tokens_details": {"reasoning_tokens": 20}}}}}
    bad = {"custom_id": "verify-1", "response": {"status_code": 500, "body": {"error": {"message": "server error"}}},
           "error": None}
    client.output = json.dumps(ok) + "\n" + json.dumps(bad) + "\n"
    state = llm.batch_state(batch_id)
    assert state.status == "done"
    result = state.results["verify-0"]
    assert result.data == {"verdicts": []} and result.model == "gpt-test (batch)"
    assert result.usage["input_tokens"] == 200 and result.usage["cache_read_input_tokens"] == 1000
    assert "server error" in state.results["verify-1"]
    assert set(client.deleted) == {"file-in", "file-out", "file-err"}  # transcript text does not stay on OpenAI
    assert llm.usage_log.as_dict() == {}  # recorded by the caller when it applies them


def test_openai_batch_states():
    for status, expected in (("in_progress", "pending"), ("validating", "pending"), ("failed", "failed"),
                             ("expired", "done")):
        client = FakeOpenAI(status)
        assert OpenAILLM(Settings(llm="openai"), client=client).batch_state("b").status == expected, status
