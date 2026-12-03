"""The deep pass checks notes and writes pages in batches: fewer calls, same per-note outcome."""

from dataclasses import replace

from agent_memory.config import Settings
from agent_memory.dreaming import Dreamer
from agent_memory.ingestion import SessionInput, ingest_sessions

from conftest import ScriptedLLM, blank_pages

SETTINGS = Settings(llm="offline", concurrency=1, skills=False)


def _chat(store, n: int) -> None:
    """One session where the user mentions n different things, each in its own turn."""
    turns = []
    for i in range(n):
        turns += [{"role": "user", "content": f"Remember that project Item{i} is due in week {i}."},
                  {"role": "assistant", "content": "Noted."}]
    ingest_sessions(store, [SessionInput.model_validate({"session_id": "s1", "user_id": "u", "turns": turns})])


def _extract_each_user_turn(kw):
    return {"operations": [
        {"op": "add", "note_id": "", "entity": f"Item{t['idx'] // 2}", "kind": "plan", "text": f"Deliverable {t['idx']} has a deadline.", "event_date": "",
         "source_turn_ids": [t["id"]], "reason": "", "relations": []}
        for t in kw["payload"]["turns"] if t["role"] == "user"]}


def _calls(llm, route):
    return [kw for r, kw in llm.calls if r == route]


def test_twelve_notes_are_checked_in_two_calls(store):
    _chat(store, 12)

    def verify(kw):  # the second note of every batch is wrong
        notes = kw["payload"]["notes"]
        return {"verdicts": [{"note_id": n["id"], "verdict": "unsupported" if i == 1 else "supported",
                              "corrected_text": "", "event_date": "", "reason": ""} for i, n in enumerate(notes)]}

    llm = ScriptedLLM({"extract": _extract_each_user_turn, "verify": verify, "page": blank_pages, "core": {"body": ""}})
    dreamer = Dreamer(store, llm, SETTINGS)
    dreamer.light_pass("u")
    assert dreamer.estimate("u")["deep"]["verify_calls"] == 2
    deep = dreamer.deep_pass("u")
    batches = _calls(llm, "verify")
    assert [len(kw["payload"]["notes"]) for kw in batches] == [10, 2]
    assert (deep.inputs_expected, deep.checked, deep.verified, deep.unsupported) == (12, 12, 10, 2)
    assert store.notes.count_unconfirmed("u") == 0


def test_shared_turns_are_sent_once(store):
    _chat(store, 3)
    llm = ScriptedLLM({"extract": lambda kw: {"operations": [  # two notes cite the same turn
        {"op": "add", "note_id": "", "entity": e, "kind": "fact", "text": f"{e} has a deadline soon.", "event_date": "",
         "source_turn_ids": ["s1:t0"], "reason": "", "relations": []} for e in ("Item0", "Deadline")]},
        "verify": lambda kw: {"verdicts": []}, "page": blank_pages, "core": {"body": ""}})
    dreamer = Dreamer(store, llm, SETTINGS)
    dreamer.light_pass("u")
    dreamer.deep_pass("u")
    (call,) = _calls(llm, "verify")
    assert [t["id"] for t in call["payload"]["turns"]] == ["s1:t0", "s1:t1"]
    assert call["user_content"].count("[s1:t0] user:") == 1


def test_a_note_without_a_verdict_stays_unconfirmed(store):
    _chat(store, 3)
    def verify(kw):  # skips the last note, invents one
        good = [{"note_id": n["id"], "verdict": "supported", "corrected_text": "", "event_date": "", "reason": ""}
                for n in kw["payload"]["notes"][:-1]]
        return {"verdicts": good + [{"note_id": "N999", "verdict": "unsupported", "corrected_text": "",
                                     "event_date": "", "reason": ""}]}

    llm = ScriptedLLM({"extract": _extract_each_user_turn, "page": blank_pages, "core": {"body": ""}, "verify": verify})
    dreamer = Dreamer(store, llm, SETTINGS)
    dreamer.light_pass("u")
    deep = dreamer.deep_pass("u")
    assert (deep.checked, deep.verified, deep.unsupported) == (2, 2, 0)
    assert store.notes.count_unconfirmed("u") == 1
    assert any("no verdict" in e for e in deep.errors)


def test_one_note_per_call_still_works(store):
    _chat(store, 3)
    llm = ScriptedLLM({"extract": _extract_each_user_turn, "page": blank_pages, "core": {"body": ""},
                       "verify": lambda kw: {"verdicts": [{"note_id": n["id"], "verdict": "supported", "corrected_text": "",
                                                           "event_date": "", "reason": ""} for n in kw["payload"]["notes"]]}})
    dreamer = Dreamer(store, llm, replace(SETTINGS, verify_batch_size=1))
    dreamer.light_pass("u")
    assert dreamer.deep_pass("u").verified == 3
    assert len(_calls(llm, "verify")) == 3


def _two_notes_per_item(kw):
    ops = []
    for t in kw["payload"]["turns"]:
        if t["role"] == "user":
            entity = f"Item{t['idx'] // 2}"
            ops += [{"op": "add", "note_id": "", "entity": entity, "kind": "plan", "text": f"Deliverable has a deadline, part {k}.",
                     "event_date": "", "source_turn_ids": [t["id"]], "reason": "", "relations": []} for k in (1, 2)]
    return {"operations": ops}


def test_pages_are_written_in_batches_and_cannot_cite_other_entities(store):
    _chat(store, 7)

    def pages(kw):
        entities = kw["payload"]["entities"]
        other = entities[-1]["notes"][0]["id"]
        out = [{"entity": e["entity"], "title": e["entity"],
                "body": f"About {e['entity']} [{e['notes'][0]['id']}] and something else [{other}]."} for e in entities]
        return {"pages": out[:-1] if len(entities) == 2 else out}  # the second batch forgets its last entity

    llm = ScriptedLLM({"extract": _two_notes_per_item, "verify": lambda kw: {"verdicts": []}, "page": pages,
                       "core": {"body": ""}})
    dreamer = Dreamer(store, llm, SETTINGS)
    dreamer.light_pass("u")
    assert dreamer.estimate("u")["deep"]["page_calls"] == 2
    deep = dreamer.deep_pass("u")
    assert [len(kw["payload"]["entities"]) for kw in _calls(llm, "page")] == [5, 2]
    assert deep.pages == 6 and any("missing from the reply" in e for e in deep.errors)
    for i in range(6):
        page = store.pages.get("u", f"Item{i}")
        own = {n.id for n in store.notes.for_user("u", entity=f"Item{i}")}
        cited = {c for c in page.body.replace("]", "[").split("[") if c.startswith("N")}
        assert cited <= own, (page.entity, page.body)
    # the forgotten entity has no page and is rebuilt next time
    assert any(store.pages.get("u", f"Item{i}") is None for i in range(7))
