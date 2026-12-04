"""The leaner answer path: built-in skills in the instructions, one search round,
the grounding check on the small model (no API calls)."""

from pathlib import Path

from agent_memory.app import MemorySystem
from agent_memory.config import DEFAULT_SMALL_MODELS, Settings
from agent_memory.llm import OpenAILLM

from conftest import ScriptedLLM
from test_openai_llm import SCHEMA, FakeOpenAI, reply

REPO_SKILLS = Path(__file__).parent.parent / "skills"


def seg(text, source="memory", turn_ids=()):
    return {"text": text, "source": source, "turn_ids": list(turn_ids)}


def scripted():
    return ScriptedLLM({
        "answer": {"abstain": False, "segments": [seg("Atlas launches March 15.", turn_ids=["demo-s3:t0"])]},
        "ground": {"segments": [{"index": 0, "about_past": True, "supported": True, "reason": ""}]},
    })


def answer_with(store, llm, **settings):
    system = MemorySystem(Settings(llm="offline", skills_dir=REPO_SKILLS, **settings), store=store, llm=llm)
    system.store.skills.sync_global(REPO_SKILLS)
    return system.agent.answer("alice", "When does Atlas launch?")


def call(llm, route):
    return next(kwargs for r, kwargs in llm.calls if r == route)


def test_defaults_are_the_lean_ones():
    s = Settings()
    assert s.max_tool_rounds == 1 and s.inline_skills and s.verify_claims
    assert Settings(llm="openai").resolved_small_model() == DEFAULT_SMALL_MODELS["openai"]
    assert Settings(llm="openai", small_model="gpt-5.5").resolved_small_model() == "gpt-5.5"


def test_builtin_skills_are_in_the_instructions_and_load_skill_is_not_offered(demo_store):
    llm = scripted()
    answer_with(demo_store, llm)
    answer = call(llm, "answer")
    assert "Built-in skills:" in answer["instructions"] and "### changed-facts" in answer["instructions"]
    assert "load_skill" not in [t["name"] for t in answer["tools"] or []]
    assert answer["max_tool_rounds"] == 1


def test_learned_skills_still_load_on_demand(demo_store):
    demo_store.skills.activate(demo_store.skills.propose("alice", "recipes", "when asked for recipes", "vegetarian only").id)
    llm = scripted()
    answer_with(demo_store, llm)
    answer = call(llm, "answer")
    assert "load_skill" in [t["name"] for t in answer["tools"]]
    assert "recipes" in answer["injected"] and "### recipes" not in answer["instructions"]


def test_inline_skills_can_be_turned_off(demo_store):
    llm = scripted()
    answer_with(demo_store, llm, inline_skills=False)
    answer = call(llm, "answer")
    assert "Skills index:" in answer["instructions"] and "### changed-facts" not in answer["instructions"]
    assert "load_skill" in [t["name"] for t in answer["tools"]]


def test_grounding_runs_on_the_small_model(demo_store):
    llm = scripted()
    answer_with(demo_store, llm, small_model="tiny-checker")
    assert call(llm, "ground")["model"] == "tiny-checker"
    assert call(llm, "answer").get("model") is None  # the answer keeps the main model


def test_openai_backend_uses_the_per_call_model():
    client = FakeOpenAI([reply('{"answer": "ok"}'), reply('{"answer": "ok"}')])
    llm = OpenAILLM(Settings(), client=client)
    llm.structured(route="ground", instructions="S", user_content="Q", schema=SCHEMA, effort="low", model="gpt-5.4-mini")
    llm.structured(route="answer", instructions="S", user_content="Q", schema=SCHEMA, effort="low")
    assert [c["model"] for c in client.calls] == ["gpt-5.4-mini", "gpt-5.5"]
    assert client.calls[0]["prompt_cache_key"] != client.calls[1]["prompt_cache_key"]  # caches are per model
