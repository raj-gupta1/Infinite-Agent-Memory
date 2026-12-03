"""Thread-aware dreaming: an episode per topic thread (light pass, no extra call), storylines
that link episodes across sessions (deep pass, no model call), and pages told by storyline."""

from dataclasses import replace

from agent_memory.config import Settings
from agent_memory.domain import Session
from agent_memory.dreaming import Dreamer
from agent_memory.ingestion import log_turn
from agent_memory.llm import OfflineLLM
from agent_memory.tracing import Trace

from conftest import ScriptedLLM, blank_pages, verdicts

SETTINGS = Settings(llm="offline", retrieval="bm25", graph=False, skills=False)

TRIP_MARCH = ["We are planning a Goa beach trip in December with flights from Pune.",
              "The Goa beach trip should include a day on a boat to see dolphins."]
PYTHON = ["My Python script crashes with an ImportError traceback for the requests module.",
          "I fixed the Python ImportError by installing requests with pip."]
TRIP_MAY = ["For the Goa beach trip we booked a hotel near the beach with a pool.",
            "The Goa hotel booking for the beach trip includes breakfast."]


def chat(store, sid, date, messages):
    session = Session(id=sid, user_id="kim", started_at=f"{date}T09:00:00")
    turns = []
    for text in messages:
        turns += [log_turn(store, session, "user", text), log_turn(store, session, "assistant", "Okay.")]
    return session, turns


def three_sessions(store):
    chat(store, "s1", "2026-03-02", TRIP_MARCH)
    chat(store, "s2", "2026-04-10", PYTHON)
    chat(store, "s3", "2026-05-20", TRIP_MAY)


def links(trace):
    return [link for e in trace.events if e["step"] == "links" for link in e["data"]["links"]]


# ---------------------------------------------------------------- light pass: episodes

def test_each_session_becomes_an_episode_titled_in_the_same_call(store):
    chat(store, "s1", "2026-03-02", TRIP_MARCH)
    llm = ScriptedLLM({"extract": {"operations": [], "episodes": [{"topic": "T1", "title": "Planning the Goa beach trip"}]}})
    stats = Dreamer(store, llm, SETTINGS).light_pass("kim")
    assert [route for route, _ in llm.calls] == ["extract"]  # no extra call for the episode
    (episode,) = store.episodes.for_session("s1")
    assert episode.title == "Planning the Goa beach trip" and episode.thread == 1 and episode.date.startswith("2026-03-02")
    assert episode.turn_ids == [f"s1:t{i}" for i in range(4)] and stats.episodes == 1


def test_a_reply_without_episodes_still_records_one(store):
    chat(store, "s1", "2026-03-02", TRIP_MARCH)
    Dreamer(store, ScriptedLLM({"extract": {"operations": []}}), SETTINGS).light_pass("kim")
    (episode,) = store.episodes.for_session("s1")
    assert episode.title == "We are planning a Goa beach trip in"  # the first words, when the model gave none


def test_a_chat_that_split_shows_its_turns_by_topic_and_gets_an_episode_per_thread(store):
    session, turns = chat(store, "c1", "2026-03-02", TRIP_MARCH + PYTHON)
    store.threads.create("c1", "kim", "Goa beach trip")
    store.threads.create("c1", "kim", "Python ImportError")
    for t in turns:
        if t.role == "user":
            store.threads.assign(t, 1 if "Goa" in t.content else 2)
    llm = ScriptedLLM({"extract": {"operations": [], "episodes": [
        {"topic": "T1", "title": "Planning the Goa trip"}, {"topic": "T2", "title": "Fixing a Python ImportError"}]}})
    Dreamer(store, llm, SETTINGS).light_pass("kim")
    prompt = llm.calls[0][1]["user_content"]
    assert "grouped by topic" in prompt and "Topic T1 (Goa beach trip):" in prompt and "Topic T2 (Python ImportError):" in prompt
    assert prompt.index("dolphins") < prompt.index("Topic T2")  # the trip's turns sit under T1
    episodes = store.episodes.for_session("c1")
    assert [(e.thread, e.title) for e in episodes] == [(1, "Planning the Goa trip"), (2, "Fixing a Python ImportError")]
    assert all("Goa" in store.transcripts.get_turns([i])[0].content for i in episodes[0].turn_ids if i.endswith(("t0", "t2")))
    assert "c1:t4" in episodes[1].turn_ids and "c1:t5" in episodes[1].turn_ids  # a reply follows its message


def test_a_continued_session_extends_its_episode(store):
    session, _ = chat(store, "s1", "2026-03-02", TRIP_MARCH[:1])
    dreamer = Dreamer(store, OfflineLLM(), SETTINGS)
    dreamer.light_pass("kim")
    log_turn(store, session, "user", TRIP_MARCH[1])
    dreamer.light_pass("kim")
    (episode,) = store.episodes.for_session("s1")
    assert episode.turn_ids == ["s1:t0", "s1:t1", "s1:t2"]


# ---------------------------------------------------------------- deep pass: storylines

def test_episodes_on_the_same_topic_across_sessions_become_one_storyline(store):
    three_sessions(store)
    dreamer = Dreamer(store, OfflineLLM(), SETTINGS)
    dreamer.light_pass("kim")
    trace = Trace()
    stats = dreamer.deep_pass("kim", trace=trace)
    by_session = {e.session_id: e for e in store.episodes.for_user("kim")}
    assert by_session["s1"].storyline == by_session["s3"].storyline != by_session["s2"].storyline
    assert [(link["episode"], link["link"]) for link in links(trace)] == [("E1", "new"), ("E2", "new"), ("E3", "joined")]
    assert stats.linked == 3 and stats.storylines == 2
    (trip,) = [s for s in store.episodes.storylines("kim") if s.seq == by_session["s1"].storyline]
    assert trip.n == 2 and "goa" in trip.entities and trip.title == by_session["s1"].title  # named by its first episode
    assert "Link episodes into storylines" in [e["title"] for e in trace.events]


def test_linking_makes_no_model_call_and_runs_once(store):
    three_sessions(store)
    llm = ScriptedLLM({"extract": lambda kw: OfflineLLM().structured(route="extract", instructions="", user_content="",
                                                                     schema={}, effort="", payload=kw["payload"]).data,
                       "verify": verdicts(), "page": blank_pages, "core": {"body": ""}})
    dreamer = Dreamer(store, llm, SETTINGS)
    dreamer.light_pass("kim")
    assert dreamer.estimate("kim")["deep"]["episodes_to_link"] == 3
    dreamer.deep_pass("kim")
    assert "storylines" not in {route for route, _ in llm.calls}
    assert store.episodes.to_link("kim") == [] and dreamer.estimate("kim")["deep"]["episodes_to_link"] == 0
    trace = Trace()
    dreamer.deep_pass("kim", trace=trace)
    assert links(trace) == []


def test_unrelated_episodes_stay_apart_under_a_strict_bar(store):
    three_sessions(store)
    dreamer = Dreamer(store, OfflineLLM(), replace(SETTINGS, storyline_link_above=1.5, storyline_shared_entity=1.5))
    dreamer.light_pass("kim")
    dreamer.deep_pass("kim")
    assert len({e.storyline for e in store.episodes.for_user("kim")}) == 3


def test_storylines_off_links_nothing(store):
    three_sessions(store)
    dreamer = Dreamer(store, OfflineLLM(), replace(SETTINGS, storylines=False))
    dreamer.run("kim")
    assert store.episodes.storylines("kim") == [] and len(store.episodes.for_user("kim")) == 3


def test_small_talk_joins_no_storyline(store):
    chat(store, "s1", "2026-03-02", ["hi there", "thanks"])
    dreamer = Dreamer(store, OfflineLLM(), SETTINGS)
    dreamer.run("kim")
    (episode,) = store.episodes.for_user("kim")
    assert episode.storyline is None and not episode.needs_link and store.episodes.storylines("kim") == []


def test_the_page_tells_the_history_by_storyline(store):
    three_sessions(store)
    pages = []
    llm = ScriptedLLM({"extract": lambda kw: OfflineLLM().structured(route="extract", instructions="", user_content="",
                                                                     schema={}, effort="", payload=kw["payload"]).data,
                       "verify": verdicts(), "core": {"body": ""},
                       "page": lambda kw: pages.append(kw["user_content"]) or blank_pages(kw)})
    dreamer = Dreamer(store, llm, SETTINGS)
    dreamer.run("kim")
    (goa,) = [p for p in pages if p.startswith("Entity: Goa")]
    story = goa.split("Storylines (episodes on the same topic across sessions):\n")[1]
    assert story.startswith("S1 ") and "(2 episodes)" in story
    assert story.index("2026-03-02 E1") < story.index("2026-05-20 E3")
    assert "E1" in story and "N1, N2" in story and "N5, N6" in story
    assert not any("Storylines" in p for p in pages if p.startswith("Entity: Python"))  # one episode: nothing to link
    offline = Dreamer(store, OfflineLLM(), SETTINGS)
    store.pages.upsert("kim", "Goa", "Goa", "", [])  # make it stale
    offline.deep_pass("kim")
    assert "Storylines:" in store.pages.get("kim", "Goa").body


def test_a_page_is_rebuilt_when_its_episodes_are_linked(store):
    chat(store, "s1", "2026-03-02", TRIP_MARCH)
    dreamer = Dreamer(store, OfflineLLM(), SETTINGS)
    dreamer.run("kim")
    assert "Storylines:" not in store.pages.get("kim", "Goa").body
    chat(store, "s3", "2026-05-20", TRIP_MAY)
    dreamer.run("kim")
    assert "Storylines:" in store.pages.get("kim", "Goa").body


# ---------------------------------------------------------------- forgetting

def test_forgetting_a_session_dissolves_its_storyline_and_the_rest_relink(store):
    three_sessions(store)
    chat(store, "s4", "2026-06-01", ["The Goa beach trip itinerary now has a spice farm visit in Goa."])
    dreamer = Dreamer(store, OfflineLLM(), SETTINGS)
    dreamer.run("kim")
    trip = store.episodes.for_session("s1")[0].storyline
    assert {e.session_id for e in store.episodes.for_user("kim") if e.storyline == trip} == {"s1", "s3", "s4"}
    store.forgetting.forget_session("s1")
    assert store.episodes.for_session("s1") == []
    assert all(s.seq != trip for s in store.episodes.storylines("kim"))  # its title came from s1
    assert {e.session_id for e in store.episodes.to_link("kim")} == {"s3", "s4"}
    dreamer.run("kim")
    s3, s4 = store.episodes.for_session("s3")[0], store.episodes.for_session("s4")[0]
    assert s3.storyline == s4.storyline is not None
    store.forgetting.forget_user("kim")
    assert store.episodes.for_user("kim") == [] and store.episodes.storylines("kim") == []


# ---------------------------------------------------------------- API

def test_the_api_lists_storylines_with_their_episodes(tmp_path):
    from pathlib import Path

    from fastapi.testclient import TestClient

    from agent_memory.api import create_app
    from agent_memory.api.runtime import Runtime

    def session(sid, date, messages):
        return {"session_id": sid, "user_id": "kim", "started_at": f"{date}T09:00:00",
                "turns": [t for m in messages for t in ({"role": "user", "content": m}, {"role": "assistant", "content": "Okay."})]}

    settings = Settings(llm="offline", db_path=tmp_path / "api.db", skills_dir=Path(__file__).parent.parent / "skills")
    with TestClient(create_app(runtime=Runtime(settings))) as client:
        client.post("/v1/ingest", json={"sessions": [session("s1", "2026-03-02", TRIP_MARCH), session("s2", "2026-04-10", PYTHON),
                                                     session("s3", "2026-05-20", TRIP_MAY), session("s4", "2026-05-21", ["hi", "thanks"])]})
        before = client.get("/v1/users/kim/storylines").json()
        assert before == {"storylines": [], "unlinked": []}
        client.post("/v1/users/kim/dream", json={"mode": "light"})
        assert len(client.get("/v1/users/kim/storylines").json()["unlinked"]) == 4
        client.post("/v1/users/kim/dream", json={"mode": "deep"})
        out = client.get("/v1/users/kim/storylines").json()
        trip, python = out["storylines"]
        assert [e["session_id"] for e in trip["episodes"]] == ["s1", "s3"] and trip["entities"] == ["goa"]
        assert trip["episodes"][0]["thread"] == "T1" and trip["episodes"][0]["note_ids"] and trip["id"].startswith("S")
        assert [e["session_id"] for e in python["episodes"]] == ["s2"]
        assert [e["session_id"] for e in out["unlinked"]] == ["s4"]  # nothing remembered from small talk
