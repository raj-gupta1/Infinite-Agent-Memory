from agent_memory.app import MemorySystem
from agent_memory.config import Settings
from agent_memory.dreaming import Dreamer
from agent_memory.ingestion import SessionInput, ingest_sessions
from agent_memory.retrieval import Retriever
from agent_memory.storage import MemoryStore, normalise_name

from conftest import ScriptedLLM

SETTINGS = Settings(llm="offline", retrieval="bm25")

FAMILY = [
    {"session_id": "f1", "user_id": "sam", "started_at": "2026-02-01T09:00:00",
     "turns": [{"role": "user", "content": "My daughter is called Priya, she turned five last week."}]},
    {"session_id": "f2", "user_id": "sam", "started_at": "2026-03-01T09:00:00",
     "turns": [{"role": "user", "content": "Priya starts kindergarten in September."}]},
    {"session_id": "f3", "user_id": "sam", "started_at": "2026-04-01T09:00:00",
     "turns": [{"role": "user", "content": "Update: Priya's first day of kindergarten moved to August."}]},
]


def op(op_, text, source, relations, note_id=""):
    return {"op": op_, "note_id": note_id, "entity": "Priya", "kind": "fact", "text": text, "event_date": "",
            "source_turn_ids": [source], "reason": "", "relations": relations}


def rel(s, p, o, entity=True):
    return {"subject": s, "predicate": p, "object": o, "object_is_entity": entity}


def extractor(kw):
    content = kw["user_content"]
    if "Session f1" in content:
        return {"operations": [op("add", "Sam's daughter is Priya, age five.", "f1:t0",
                                  [rel("user", "has_daughter", "Priya"), rel("Priya", "age", "5", False)])]}
    if "Session f2" in content:
        return {"operations": [op("add", "Priya starts kindergarten in September 2026.", "f2:t0",
                                  [rel("Priya", "starts_kindergarten", "2026-09", False)])]}
    old = next(line.split("]")[0][1:] for line in content.splitlines() if "kindergarten" in line and line.startswith("[N"))
    return {"operations": [op("supersede", "Priya starts kindergarten in August 2026.", "f3:t0",
                              [rel("Priya", "starts_kindergarten", "2026-08", False)], note_id=old)]}


def build(store):
    ingest_sessions(store, [SessionInput.model_validate(s) for s in FAMILY])
    llm = ScriptedLLM({"extract": extractor})
    Dreamer(store, llm, SETTINGS).light_pass("sam")
    return store


def test_relations_carry_note_provenance(store):
    build(store)
    rels = {r.predicate: r for r in store.graph.relations_for_user("sam", status=None) if r.status == "active"}
    assert rels["has_daughter"].source_turn_ids == ["f1:t0"] and rels["has_daughter"].note_id
    assert rels["starts_kindergarten"].object == "2026-08"


def test_superseding_a_note_retires_its_relations(store):
    build(store)
    history = [r for r in store.graph.relations_for_user("sam", status=None) if r.predicate == "starts_kindergarten"]
    old = next(r for r in history if r.object == "2026-09")
    assert old.status == "superseded" and old.valid_to == "2026-04-01T09:00:00"


def test_graph_reaches_turns_keywords_miss(store):
    """'my daughter ... school' shares no words with 'Priya starts kindergarten'."""
    build(store)
    question = "When does my daughter start school?"
    without = Retriever(store, Settings(llm="offline", retrieval="bm25", graph=False)).search("sam", question)
    with_graph = Retriever(store, SETTINGS).search("sam", question)
    assert "f3:t0" not in without.turn_ids
    assert "f3:t0" in with_graph.turn_ids
    assert any(r.predicate == "starts_kindergarten" and r.hop >= 1 for r in with_graph.relations)


def test_same_as_merges_entities(store):
    g = store.graph
    g.add_relation("u", "user", "has_mother", "Linda", object_is_entity=True, note_id=None, source_turn_ids=[], valid_from=None)
    g.add_relation("u", "Mom", "lives_in", "Lisbon", object_is_entity=True, note_id=None, source_turn_ids=[], valid_from=None)
    assert g.add_relation("u", "Linda", "same_as", "my mom", object_is_entity=True, note_id=None, source_turn_ids=[], valid_from=None) is None
    linda = g.find_entity("u", "Mom")
    assert linda.name == "Linda" and {"linda", "mom"} <= set(linda.aliases)
    assert {r.predicate for r in g.relations_of([linda.id])} == {"has_mother", "lives_in"}


def test_hub_nodes_do_not_flood(store):
    g = store.graph
    for i in range(40):
        g.add_relation("u", "user", "likes", f"Thing{i}", object_is_entity=True, note_id=None, source_turn_ids=[], valid_from=None)
    found = g.neighbourhood("u", "user", hops=2, per_node=8, limit=30)
    assert len(found) <= 30 and len([r for r in found if r.hop == 1]) <= 8


def test_users_have_separate_graphs(store):
    g = store.graph
    g.add_relation("a", "user", "has_dog", "Rex", object_is_entity=True, note_id=None, source_turn_ids=[], valid_from=None)
    assert g.find_entity("b", "Rex") is None and g.neighbourhood("b", "Rex") == []
    assert normalise_name("  My  Daughter ") == "daughter"


def test_graph_persists_and_cli_shows_it(tmp_path, capsys):
    from agent_memory.cli import main

    db = tmp_path / "g.db"
    with MemoryStore(db) as store:
        build(store)
    assert main(["--db", str(db), "--llm", "offline", "graph", "--user", "sam", "--query", "my daughter"]) == 0
    out = capsys.readouterr().out
    assert "has_daughter" in out and "starts_kindergarten" in out


def test_offline_pipeline_builds_a_graph(demo_store):
    MemorySystem(Settings(llm="offline"), store=demo_store).dream("alice")
    assert demo_store.graph.relations_for_user("alice")
