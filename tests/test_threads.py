"""Topic threads: routing without an LLM call, the prompt per thread, the answer's label, open_thread."""

from dataclasses import replace

import numpy as np

from agent_memory.agent import MemoryAgent
from agent_memory.agent.threads import ThreadRouter
from agent_memory.agent.tools import MemoryTools
from agent_memory.config import Settings
from agent_memory.domain import Session
from agent_memory.ingestion import log_turn
from agent_memory.retrieval import Evidence, Retriever

from conftest import ScriptedLLM

# bm25: no embedder, so routing uses the lexical hash embedder (shared content words)
SETTINGS = Settings(llm="offline", retrieval="bm25", graph=False, max_tool_rounds=1, verify_claims=False,
                    skills=False, threads_min_tokens=40, thread_new_below=0.2, thread_return_above=0.3,
                    thread_return_margin=0.1)
SESSION = Session(id="c1", user_id="kim", started_at="2026-07-01T09:00:00")

TRIP = ["We are planning a Goa beach trip in December with flights from Pune.",
        "For the Goa beach trip we want a hotel near the beach with a pool.",
        "Should the Goa beach trip hotel include breakfast for the December stay?"]
PYTHON = ["My Python script crashes with an ImportError traceback for the requests module.",
          "The Python ImportError traceback still shows after installing the requests module with pip."]


class Chat:
    """A live chat through MemoryAgent with a scripted answer model that records each prompt."""

    def __init__(self, store, settings=SETTINGS, topic=None):
        self.store = store
        self.topics = list(topic or [])
        self.llm = ScriptedLLM({"answer": self._answer})
        self.agent = MemoryAgent(store, self.llm, settings, Retriever(store, settings))
        self.history = []
        self.prompts = []

    def _answer(self, kw):
        self.prompts.append(kw)
        out = {"segments": [{"text": "Okay.", "source": "general", "turn_ids": []}], "abstain": False}
        if self.topics:  # scripted labels; without one, routing stands as it is
            out["topic"] = self.topics.pop(0)
        return out

    def say(self, text):
        turn = log_turn(self.store, SESSION, "user", text)
        answer = self.agent.answer("kim", text, now="2026-07-01T09:00:00", history=list(self.history), current_turn=turn)
        self.history += [turn, log_turn(self.store, SESSION, "assistant", answer.answer)]
        return self.store.answers.get(answer.id)["thread"]


def _session_text(prompt):
    return "\n".join(m["content"] for m in prompt["history"])


def test_short_chats_stay_in_one_thread_and_the_answer_names_it(store):
    chat = Chat(store, replace(SETTINGS, threads_min_tokens=10_000),
                topic=[{"change": "same", "thread": "", "title": "Goa beach trip"}])
    first = chat.say(TRIP[0])
    assert first["decision"] == "first" and first["thread"] == "T1"
    later = [chat.say(text)["decision"] for text in TRIP[1:] + PYTHON]
    assert later == ["off"] * 4  # nothing embedded, nothing split
    (thread,) = store.threads.for_session("c1")
    assert thread.title == "Goa beach trip" and thread.n == 0
    assert "Python" in _session_text(chat.prompts[-1]) and "Goa" in _session_text(chat.prompts[-1])


def test_a_new_topic_starts_a_thread_and_leaves_the_old_one_out_of_the_prompt(store):
    chat = Chat(store)
    for text in TRIP:
        chat.say(text)
    switch = chat.say(PYTHON[0])
    assert switch["decision"] == "new" and switch["thread"] == "T2" and switch["previous"] == "T1"
    follow = chat.say(PYTHON[1])
    assert follow["decision"] == "continue" and follow["thread"] == "T2" and follow["threads_in_prompt"]
    session = _session_text(chat.prompts[-1])
    assert "ImportError" in session and "pool" not in session  # trip turns are not in the prompt verbatim
    assert "[T1]" in session and "Other topics earlier in this chat" in session  # ... but one line says they exist
    assert follow["hidden"] == ["T1"]
    assert "open_thread" in [t["name"] for t in chat.prompts[-1]["tools"]]
    assert set(follow["scores"]) == {"T1", "T2"} and follow["scores"]["T2"] > follow["scores"]["T1"]


def test_going_back_to_an_earlier_topic(store):
    chat = Chat(store)
    for text in TRIP + PYTHON:
        chat.say(text)
    back = chat.say("Back to the Goa beach trip: which hotel near the beach did we like?")
    assert back["decision"] == "return" and back["thread"] == "T1"
    session = _session_text(chat.prompts[-1])
    assert "pool" in session and "installing the requests module" not in session and "[T2]" in session


def test_follow_up_wording_continues_the_thread(store):
    chat = Chat(store)
    for text in TRIP:
        chat.say(text)
    assert chat.say("And what about visas?")["decision"] == "continue"


def test_the_search_query_includes_the_previous_message_of_the_thread(store):
    chat = Chat(store)
    chat.say("My sister Maya just moved to Lisbon for a new job at a design studio.")
    routed = chat.say("What should I send her as a housewarming gift?")
    assert routed["query"].startswith("My sister Maya") and routed["query"].endswith("housewarming gift?")


def test_the_answer_label_corrects_the_routing_for_the_next_message(store):
    # routing continues (follow-up wording), but the model says it is a new topic
    chat = Chat(store, topic=[{"change": "same", "thread": "", "title": "Goa beach trip"}] * 3
                + [{"change": "new", "thread": "", "title": "Laptop battery"}])
    for text in TRIP:
        chat.say(text)
    moved = chat.say("Also my laptop battery drains overnight even when it is shut down.")
    assert moved["decision"] == "continue" and moved["label"]["moved"] and moved["label"]["thread"] == "T2"
    titles = {t.label: t.title for t in store.threads.for_session("c1")}
    assert titles == {"T1": "Goa beach trip", "T2": "Laptop battery"}
    nxt = chat.say("Is a battery drain like that normal for a new laptop?")
    assert nxt["previous"] == "T2"


def test_the_answer_label_can_send_a_message_back(store):
    chat = Chat(store, topic=[{"change": "same", "thread": "", "title": ""}] * 5
                + [{"change": "return", "thread": "T1", "title": "Goa beach trip"}])
    for text in TRIP + PYTHON:
        chat.say(text)
    routed = chat.say("Which month did we pick?")  # follow-up wording would keep it in T2
    assert routed["label"]["thread"] == "T1" and routed["label"]["moved"]
    assert chat.say("Which month did we pick, again?")["previous"] == "T1"


def test_a_new_thread_made_for_one_message_is_removed_when_the_answer_merges_it(store):
    chat = Chat(store, topic=[{"change": "same", "thread": "", "title": ""}] * 3
                + [{"change": "same", "thread": "", "title": ""}])
    for text in TRIP:
        chat.say(text)
    routed = chat.say(PYTHON[0])
    assert routed["decision"] == "new" and routed["label"]["moved"] and routed["label"]["thread"] == "T1"
    assert [t.label for t in store.threads.for_session("c1")] == ["T1"]


def test_open_thread_makes_a_hidden_topic_citable(store):
    turns = [log_turn(store, SESSION, "user", TRIP[0]), log_turn(store, SESSION, "assistant", "Lovely.")]
    evidence = Evidence()
    tools = MemoryTools(store, None, SETTINGS, "kim", evidence, set(), hidden_threads={"T1": turns})
    assert "open_thread" in [d["name"] for d in tools.definitions()]
    out = tools.handle("open_thread", {"thread": "t1"})
    assert "[c1:t0] user: We are planning a Goa beach trip" in out
    assert evidence.turn_ids == {"c1:t0", "c1:t1"} and tools.opened_threads == ["T1"]
    assert "no hidden topic" in tools.handle("open_thread", {"thread": "T9"})


def test_a_chat_from_before_threads_gets_one_thread(store):
    history = [log_turn(store, SESSION, role, text) for role, text in
               (("user", TRIP[0]), ("assistant", "Nice."), ("user", TRIP[1]), ("assistant", "Sure."))]
    router = ThreadRouter(store, SETTINGS, None)
    turn = log_turn(store, SESSION, "user", TRIP[2])
    routing = router.route("kim", history, turn)
    assert routing.decision == "first" and routing.num == 1
    assert set(store.threads.of_turns("c1", [*history, turn]).values()) == {1}


def test_forgetting_a_session_removes_its_threads(store):
    chat = Chat(store)
    for text in TRIP + PYTHON:
        chat.say(text)
    assert store.threads.for_session("c1")
    store.forgetting.forget_session("c1")
    assert store.threads.for_session("c1") == [] and store.threads.assignments("c1") == {}


def test_threads_off_keeps_the_old_behaviour(store):
    chat = Chat(store, replace(SETTINGS, threads=False))
    for text in TRIP + PYTHON:
        assert chat.say(text) is None
    assert store.threads.for_session("c1") == []


def test_vector_hits_below_the_floor_are_dropped(store):
    from agent_memory.embeddings import HashEmbedder, VectorIndex

    log_turn(store, SESSION, "user", TRIP[0])
    index = VectorIndex(store, HashEmbedder())
    index.sync("kim")
    query = index.embed_query("Goa beach trip flights")
    assert index.search("kim", "turn", query, 5)
    assert index.search("kim", "turn", query, 5, min_score=0.99) == []
    assert index.search("kim", "turn", -query, 5) == []  # never below zero
    assert np.isclose(float(np.linalg.norm(query)), 1.0)
