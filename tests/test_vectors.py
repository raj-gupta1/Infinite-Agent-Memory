from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent_memory.config import Settings
from agent_memory.dreaming import Dreamer
from agent_memory.embeddings import HashEmbedder, OpenAIEmbedder, VectorIndex, make_embedder
from agent_memory.llm import OfflineLLM
from agent_memory.retrieval import Retriever, rrf
from agent_memory.storage import MemoryStore

# A tiny "semantic" embedder: words in the same concept share a dimension, so
# paraphrases with no shared words still match. Stands in for a real model.
CONCEPTS = {"sport": 0, "marathon": 0, "training": 0, "preparing": 0, "run": 0,
            "pet": 1, "dog": 1, "beagle": 1, "puppy": 1, "launch": 2, "atlas": 2, "release": 2}


class ConceptEmbedder:
    model = "concept-test"

    def __init__(self):
        self.usage = {"calls": 0, "texts": 0, "input_tokens": 0}
        self.seen: list[str] = []

    def embed(self, texts):
        self.usage["calls"] += 1
        out = []
        for text in texts:
            self.seen.append(text)
            vec = np.zeros(8, dtype=np.float32)
            for word in text.lower().replace("?", " ").replace(".", " ").replace(",", " ").split():
                if word in CONCEPTS:
                    vec[CONCEPTS[word]] += 1
            norm = np.linalg.norm(vec)
            out.append(vec / norm if norm else vec)
        return out


def test_vectors_find_paraphrases_bm25_misses(demo_store):
    question = "What sport am I preparing for?"
    bm25 = Retriever(demo_store, Settings(llm="offline", retrieval="bm25")).search("alice", question)
    assert "demo-s2:t2" not in bm25.turn_ids
    index = VectorIndex(demo_store, ConceptEmbedder())
    for mode in ("vector", "hybrid"):
        evidence = Retriever(demo_store, Settings(llm="offline", retrieval=mode), index).search("alice", question)
        assert "demo-s2:t2" in evidence.turn_ids, mode


def test_sync_is_incremental_and_cached(demo_store):
    embedder = ConceptEmbedder()
    index = VectorIndex(demo_store, embedder)
    first = index.sync("alice")
    assert first == {"turn": 12}
    assert index.sync("alice") == {}  # nothing new: no embedding calls
    calls = embedder.usage["calls"]
    Dreamer(demo_store, OfflineLLM(), Settings(llm="offline")).run("alice")
    added = index.sync("alice")
    assert added["note"] >= 5 and added.get("page", 0) >= 1 and "turn" not in added
    assert embedder.usage["calls"] == calls + 1  # one batch for all new notes and pages


def test_identical_text_is_embedded_once_across_users(store):
    from agent_memory.ingestion import SessionInput, ingest_sessions

    same = {"role": "user", "content": "I am training for a marathon."}
    ingest_sessions(store, [SessionInput.model_validate({"session_id": f"s-{u}", "user_id": u, "turns": [same]}) for u in ("a", "b")])
    embedder = ConceptEmbedder()
    index = VectorIndex(store, embedder)
    index.sync("a")
    index.sync("b")
    assert embedder.seen.count("user: I am training for a marathon.") == 1


def test_vectors_persist_across_restart(tmp_path):
    from agent_memory.ingestion import ingest_sessions, load_sessions

    from conftest import EXAMPLE

    db = tmp_path / "v.db"
    with MemoryStore(db) as store:
        ingest_sessions(store, load_sessions(EXAMPLE))
        VectorIndex(store, ConceptEmbedder()).sync("alice")
    with MemoryStore(db) as store:
        embedder = ConceptEmbedder()
        index = VectorIndex(store, embedder)
        assert index.sync("alice") == {}
        hits = index.search("alice", "turn", index.embed_query("my dog"), k=3)
        assert hits and hits[0][0] == "demo-s1:t0"
        assert embedder.seen == ["my dog"]  # only the query was embedded


def test_unrelated_items_are_not_returned(demo_store):
    index = VectorIndex(demo_store, ConceptEmbedder())
    index.sync("alice")
    assert index.search("alice", "turn", index.embed_query("quantum chemistry"), k=5) == []


def test_openai_embedder_request_and_batching():
    calls = []

    def create(**kw):
        calls.append(kw)
        data = [NS(index=i, embedding=[float(i + 1), 0.0, 0.0]) for i in range(len(kw["input"]))]
        return NS(data=list(reversed(data)), usage=NS(prompt_tokens=7 * len(kw["input"])))

    embedder = OpenAIEmbedder(client=NS(embeddings=NS(create=create)))
    vectors = embedder.embed(["a"] * 130 + [""])
    assert [len(c["input"]) for c in calls] == [128, 3]  # batches of at most 128
    assert calls[0]["model"] == "text-embedding-3-small" and "dimensions" not in calls[0]
    assert calls[1]["input"][-1] == "(empty)"  # the API rejects empty strings
    assert len(vectors) == 131 and np.isclose(np.linalg.norm(vectors[0]), 1.0)
    assert embedder.usage == {"calls": 2, "texts": 131, "input_tokens": 917}
    small = OpenAIEmbedder(dimensions=256, client=NS(embeddings=NS(create=create)))
    small.embed(["x"])
    assert calls[-1]["dimensions"] == 256 and small.model == "text-embedding-3-small@256"


def test_make_embedder_and_modes(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert isinstance(make_embedder(Settings()), OpenAIEmbedder)
    assert isinstance(make_embedder(Settings(llm="offline")), HashEmbedder)
    assert make_embedder(Settings(retrieval="bm25")) is None
    with pytest.raises(ValueError):
        Retriever(None, Settings(retrieval="vector"), None)


def test_rrf_rewards_agreement():
    scores = rrf(["a", "b", "c"], ["b", "a", "d"])
    assert sorted(scores, key=lambda k: -scores[k])[:2] in (["a", "b"], ["b", "a"])
    assert scores["d"] < scores["c"] or scores["d"] == scores["c"]


def test_cli_index_and_ask_offline(tmp_path, capsys):
    from agent_memory.cli import main

    from conftest import EXAMPLE

    common = ["--db", str(tmp_path / "c.db"), "--llm", "offline"]
    assert main([*common, "ingest", str(EXAMPLE)]) == 0
    assert main([*common, "index", "--user", "alice"]) == 0
    assert '"turn": 12' in capsys.readouterr().out
    assert main([*common, "dream", "--user", "alice"]) == 0
    assert '"runs"' in capsys.readouterr().out
    assert main([*common, "--retrieval", "bm25", "index"]) == 1  # vectors are off in bm25 mode
