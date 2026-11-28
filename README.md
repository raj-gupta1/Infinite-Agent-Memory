# Infinite Agent Memory

Persistent, provenance-first memory for LLM agents:

- **Ingestion:** interactions are ingested as append-only transcripts.
- **Dreaming agent:** an offline job that turns transcripts into versioned notes, wiki pages and a small
  injected context.
- **Answers:** every answer about the past cites the exact turns it rests on, and code removes any claim that
  can't be traced.

- Design: [DESIGN.md](DESIGN.md)
- Architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Evaluation: in progress (`EVAL.md`)

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the dependencies: `openai`,
`anthropic` (optional backend), `pydantic`, and `pytest` for development.

```bash
uv sync
uv run pytest          # 51 tests, offline, about 1 second
```

The default backend is OpenAI. Set your key in your shell (`export OPENAI_API_KEY=...`) and choose the
model with `AGENT_MEMORY_MODEL` (default `gpt-5.5`). If the model doesn't accept `reasoning_effort`, set
`AGENT_MEMORY_REASONING=0`. To use Claude instead, pass `--llm anthropic` and set `ANTHROPIC_API_KEY`.

Without a key, add `--llm offline` (or `export AGENT_MEMORY_LLM=offline`) to use the deterministic stub
model. It runs every command end to end, but its answers are crude. It exists for tests and demos, not for
results.

## Quick start

```bash
# 1. Ingest three example sessions for user "alice"
uv run agent-memory ingest examples/sessions.json

# 2. Run the Dreaming agent: light pass (extract notes) + deep pass (verify, pages, injected context)
uv run agent-memory dream --user alice

# 3. Inspect memory
uv run agent-memory notes --user alice --all     # notes with their source turns; superseded ones marked
uv run agent-memory note N3                      # one note: sources and version history
uv run agent-memory pages --user alice
uv run agent-memory core --user alice            # the injected context

# 4. Ask a question; every claim cites turn ids
uv run agent-memory ask --user alice "When is the Atlas launch now?"

# 5. Show the evidence behind the last answer
uv run agent-memory trace
```

### Live sessions and persistence across restarts

```bash
# Session 1: tell the agent something; the session is logged and dreaming runs when it ends
uv run agent-memory chat --user sam --message "My daughter Priya starts kindergarten in September."

# Later, in a new process: memory comes back with the source turn
uv run agent-memory chat --user sam --message "When does Priya start kindergarten?"
```

Run `chat` without `--message` for an interactive session (type `exit` to end it). `--dream deep` also runs
the deep pass at the end.

## Commands

| Command | What it does |
|---|---|
| `ingest PATH` | Load sessions (JSON list or JSONL) into transcripts. Idempotent |
| `index [--user U]` | Embed new or changed turns, notes and pages for vector search (also runs lazily before each search) |
| `dream --user U [--light-only]` | Run the Dreaming agent. Prints per-run stats and token usage, including cache reads |
| `ask --user U "question" [--now DATE] [--json]` | Answer from memory with claim-level citations |
| `chat --user U [--message M ...] [--dream none\|light\|deep]` | A live session. Every turn is logged |
| `trace [ANSWER_ID]` | Each claim with its source turns, session dates and derived notes |
| `notes`, `note ID`, `pages`, `core`, `stats` | Inspect what memory holds |
| `config` | Print the resolved configuration |

Global options:
- `--db PATH` (default `.memory/memory.db`, or `$AGENT_MEMORY_DB`);
- `--llm openai|anthropic|offline` (default `openai`, or `$AGENT_MEMORY_LLM`);
- `--retrieval hybrid|bm25|vector` (default `hybrid`, or `$AGENT_MEMORY_RETRIEVAL`).

Other settings come from environment variables, all read in `src/agent_memory/config.py`:
- `AGENT_MEMORY_MODEL` and `AGENT_MEMORY_REASONING`;
- `AGENT_MEMORY_ANSWER_EFFORT` and `AGENT_MEMORY_DREAM_EFFORT`;
- `AGENT_MEMORY_CORE_BUDGET`;
- `AGENT_MEMORY_EVIDENCE_BUDGET`;
- `AGENT_MEMORY_MAX_TOOL_ROUNDS`;
- `AGENT_MEMORY_EMBEDDER` (`openai`, `offline` or `none`), `AGENT_MEMORY_EMBEDDING_MODEL` (default
  `text-embedding-3-small`) and `AGENT_MEMORY_EMBEDDING_DIMS`.

## Input format

```json
{"session_id": "s1", "user_id": "alice", "started_at": "2026-03-01T10:00:00",
 "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

- Turn ids default to `<session_id>:t<index>`. A turn may carry its own `id` (benchmark adapters use this to
  keep gold-evidence ids).
- `ts` per turn is optional and defaults to the session's `started_at`.

## Layout

```
src/agent_memory/
  store.py        SQLite + FTS5: transcripts, notes (+versions), pages, injected context, answer records
  ingest.py       session ingestion and live turn logging
  dreaming.py     the Dreaming agent: light pass (extract/reconcile), deep pass (verify, pages, core)
  staging.py      plain-code checks applied to everything dreaming proposes
  retrieval.py    hybrid retrieval: BM25 + vector rankings fused (RRF), note-to-turn expansion, evidence budget
  embeddings.py   text-embedding-3-small embedder, vector cache and per-user index in SQLite, cosine search
  agent.py        answering with memory_search / memory_write tools
  provenance.py   claim validation and the abstention rule
  llm.py          model interface + Claude backend; usage log
  openai_llm.py   OpenAI backend (default): strict structured output, tool loop, prompt_cache_key
  prompts.py      frozen instructions and output schemas for every model route
  fake_llm.py, offline_routes.py   deterministic stub model for tests and key-less demos
  cli.py          the agent-memory command
docs/             architecture notes and diagrams
examples/         sample sessions
tests/            offline test suite
```

## Cost and runtime

- Ingestion and dreaming make one model call per session (light pass), plus calls for verification, pages and
  the injected context (deep pass).
- An answer is one call, plus up to `AGENT_MEMORY_MAX_TOOL_ROUNDS` extra search rounds.
- `dream` prints token usage per route, including cache reads, so real costs show up as you run.
- Measured figures for a benchmark run will be in `EVAL.md`.

## Branches

- `main` holds releases.
- `development` is the integration branch.
- Each piece of work happens on a `feature/*` branch and is merged into `development` with a merge commit.
