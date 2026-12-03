# HTTP API

The memory system as a REST service, built with FastAPI. The OpenAPI schema is the reference:

- **Interactive docs:** Swagger UI at `/docs`, ReDoc at `/redoc`, raw schema at `/openapi.json`.
- **Web console:** `/ui` (and `/` redirects there). It uses only the endpoints below.
- **Committed schema:** [openapi.json](openapi.json). `tests/test_api.py` checks that it matches the code.
  Regenerate it with `uv run agent-memory --llm offline openapi > docs/openapi.json`.

## Run it

```bash
uv run agent-memory serve                         # http://127.0.0.1:8000  (reads .env)
uv run agent-memory --llm offline serve           # no API key: deterministic stub model
uv run uvicorn --factory agent_memory.api:create_app --host 0.0.0.0 --port 8000 --workers 4
```

The server is stateless: everything lives in the SQLite file, so restarts lose nothing and several workers
can share one database (WAL mode). The one exception is background job *status* (see Dreaming).

## Conventions

| Topic | Rule |
|---|---|
| Versioning | Every resource is under `/v1` |
| Scoping | Resources are scoped by user (`/v1/users/{user_id}/...`). Every lookup checks ownership, so another user's ids return 404 |
| Auth | If the server sets `AGENT_MEMORY_API_KEY`, send it as `Authorization: Bearer <key>` or `X-API-Key: <key>`. Unset means open (local development). `/healthz` and `/readyz` are always open |
| Errors | `application/problem+json` (RFC 7807): `{type, title, status, detail, request_id}`. 400 bad value, 401 auth, 404 not found or not yours, 409 conflict (for example a changed turn under an existing id), 422 invalid body, 502 the model call failed or was declined |
| Tracing | Every response carries `X-Request-ID` (echoed if you send one) and `X-Process-Time-Ms` |
| Pagination | List endpoints take `limit` and `offset` and return `{items, total, limit, offset}` |
| Idempotency | `POST /v1/ingest` is idempotent: re-sending a session adds nothing |
| Destructive calls | `DELETE` endpoints are dry runs unless `dry_run=false` |

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/healthz` | Liveness |
| GET | `/readyz` | Readiness: database reachable; reports backend, model, embedder, and the names of any missing API key variables |
| POST | `/v1/ingest` | Load past sessions (idempotent) |
| POST | `/v1/users/{user_id}/memory` | Add a note or document: one turn per paragraph, searchable at once; then dream it with `mode: light` and its `session_ids` |
| POST | `/v1/users/{user_id}/sessions` | Start a live session |
| GET | `/v1/users/{user_id}/sessions` | List sessions (paginated) |
| GET | `/v1/users/{user_id}/sessions/{session_id}` | Transcript, compaction state, and context usage (`context`: tokens the session adds to the next prompt, against the budget) |
| POST | `/v1/users/{user_id}/sessions/{session_id}/messages` | Send a message: logs it, answers from memory with citations, logs the reply; compacts long sessions; then the memory saver may start a background save (see `memory` below) |
| POST | `/v1/users/{user_id}/sessions/{session_id}/messages/stream` | The same, streamed: each pipeline step as it happens (SSE) |
| POST | `/v1/users/{user_id}/sessions/{session_id}/end` | Save now: dreaming runs for the user (`auto` lets the scheduler decide). Waits for a background save of the same user that is already running |
| POST | `/v1/users/{user_id}/sessions/{session_id}/end/stream` | The same, streamed: the scheduler's decision and each dreaming step (SSE) |
| POST | `/v1/users/{user_id}/sessions/{session_id}/compact` | Compact now, like `/compact`: everything but the last `keep_turns` (default 2) goes into the cited summary (of the current topic thread, when the chat has several) |
| DELETE | `/v1/users/{user_id}/sessions/{session_id}` | Forget a session and everything derived from it |
| POST | `/v1/users/{user_id}/ask` | One-shot question from memory |
| POST | `/v1/users/{user_id}/ask/stream` | The same, streamed (SSE) |
| GET | `/v1/users/{user_id}/answers` | A user's answers, newest first (paginated) |
| GET | `/v1/users/{user_id}/answers/{answer_id}` | Trace an answer: each claim with its source turns and notes; removed statements with reasons; its `pipeline` |
| GET | `/v1/users` | Users with memory, with counts |
| GET | `/v1/users/{user_id}/turns?ids=a,b` | Transcript turns by id (to show what a citation points to) |
| GET | `/v1/users/{user_id}/notes` | Memory notes (`status=active\|all`, paginated) |
| GET | `/v1/users/{user_id}/notes/{note_id}` | A note with its source turns and version history |
| GET | `/v1/users/{user_id}/graph` | Memory graph, or the neighbourhood of `?query=` |
| GET | `/v1/users/{user_id}/pages` | Wiki pages |
| GET | `/v1/users/{user_id}/storylines` | Storylines: episodes (one per topic of a chat, titled by dreaming) on the same topic across chats, oldest first, each with its notes; plus `unlinked` episodes |
| GET | `/v1/users/{user_id}/core` | The injected context (404 before the first deep pass) |
| GET | `/v1/users/{user_id}/stats` | Counts per layer |
| GET | `/v1/users/{user_id}/activity` | What memory did, newest first: answers (evidence used, prompt sizes, injected-context version), dreaming runs with the notes they changed, notes the agent saved, injected-context versions with the previous one |
| DELETE | `/v1/users/{user_id}` | Forget a user entirely |
| GET | `/v1/skills` | Built-in skills |
| GET | `/v1/users/{user_id}/skills` | Skills used for this user (`all=true` adds proposals and history) |
| GET | `/v1/users/{user_id}/skills/{skill_id}` | A skill with its gate report |
| POST | `/v1/users/{user_id}/skills/{skill_id}/approve` | Approve a pending proposal |
| POST | `/v1/users/{user_id}/skills/{skill_id}/reject` | Reject a pending proposal |
| POST | `/v1/users/{user_id}/dream` | Run dreaming (`deep`, `light` or `auto`); `background: true` returns 202 with a job; `session_ids` limits a light pass to those sessions |
| POST | `/v1/users/{user_id}/dream/stream` | The same, streamed: each extracted session and each deep-pass step (SSE) |
| GET | `/v1/users/{user_id}/dream/runs` | Dreaming history, the scheduler's signals, learned threshold and next decision |
| GET | `/v1/jobs/{job_id}` | Background job status and result |
| GET | `/v1/eval/configs` | Evaluation configs in `evals/` (or `AGENT_MEMORY_EVALS_DIR`), with what blocks each from running (missing keys or packages) |
| POST | `/v1/eval/plan` | Sizes and an input-token estimate for a config; no model calls (downloads the dataset if needed) |
| POST | `/v1/eval/run` | Start a run as a background job (202); a real-model run needs `confirm: true`; poll `/v1/jobs/{id}` for `progress` |
| GET | `/v1/eval/runs` | Evaluation runs found under `runs/` (or `AGENT_MEMORY_RUNS_DIR`), finished or in progress (`running`, `has_results`) |
| GET | `/v1/eval/runs/{name}` | One run's `results.json` |
| GET | `/v1/eval/runs/{name}/live` | A run's progress so far (answered, failed, graded, accuracy per system) and the tails of its `run.log` and `app.log`; works for runs started from the console or the command line |

## Walkthrough with curl

```bash
BASE=http://127.0.0.1:8000
H='content-type: application/json'

# 1. Load past sessions (idempotent)
curl -s -X POST $BASE/v1/ingest -H "$H" -d "{\"sessions\": $(cat examples/sessions.json)}"

# 2. Dream: extract notes, build the graph, pages and injected context
curl -s -X POST $BASE/v1/users/alice/dream -H "$H" -d '{"mode": "deep"}'

# 3. Ask: every fact about the past comes back as a claim with its source turns
curl -s -X POST $BASE/v1/users/alice/ask -H "$H" -d '{"question": "When is the Atlas launch now?"}'
# -> {"id": "A1", "answer": "...", "claims": [{"text": "...", "turn_ids": ["demo-s3:t0"]}], "removed": [], ...}

# 4. Trace that answer to the transcript
curl -s $BASE/v1/users/alice/answers/A1

# 5. A live session: start, talk, end (dreaming runs in the background)
curl -s -X POST $BASE/v1/users/alice/sessions -H "$H" -d '{"session_id": "today"}'
curl -s -X POST $BASE/v1/users/alice/sessions/today/messages -H "$H" -d '{"content": "Biscuit has a vet visit on Friday."}'
curl -s -X POST $BASE/v1/users/alice/sessions/today/end -H "$H" -d '{"dream": "auto", "background": true}'
curl -s $BASE/v1/jobs/<job id from the previous response>

# 6. Forget a session: a dry run first, then for real
curl -s -X DELETE "$BASE/v1/users/alice/sessions/demo-s1"
curl -s -X DELETE "$BASE/v1/users/alice/sessions/demo-s1?dry_run=false"
```

## Watching the pipeline (server-sent events)

Each `/stream` endpoint takes the same body as its plain counterpart and answers with `text/event-stream`:

```
event: step
data: {"step": "signals", "title": "Search signals", "at_ms": 3.1, "data": {"rankings": {...}, "duration_ms": 2.4}}

event: step
data: {"step": "fusion", "title": "Fused evidence (RRF)", "at_ms": 3.6, "data": {"notes": [...], "turns": [...], "used_tokens": 510}}
...
event: done
data: <the plain endpoint's response body>
```

If the work fails, the last event is `event: error` with `{title, status, detail}`. Ownership is checked before
the stream starts, so a wrong user or session is still a plain 404.

| Step | When |
|---|---|
| `logged` | the user's turn, and later the reply, were appended to the transcript |
| `message` | the question and the date used |
| `thread` | topic routing: the message's thread and the previous one, the decision (`first`, `off`, `continue`, `new`, `return`) and why, similarity to each thread, the search query |
| `session` | session context: turns, budget, whether this message compacted the session, the summary |
| `signals` | each search signal's ranked ids per layer (BM25, vectors, graph) and the graph relations found |
| `fusion` | the fused evidence with scores, and the token budget used |
| `context` | the prompt blocks in cache order with sizes, skills and tools offered, citable turns |
| `tool` | a tool call (`memory_search`, `load_skill`, `open_thread`, `memory_write`) with its result, as it happens |
| `model` | the model's raw segments, usage (including cache reads), stop reason, duration |
| `topic` | the answer's topic label: the thread it named, whether it moved the message, the title |
| `check` | the structural check: each segment kept or removed, with the reason |
| `ground` | the grounding check's verdicts and removals |
| `answer` | the final answer, claims and removed statements, and its `meter` (calls and tokens) |
| `schedule`, `adapt` | dreaming: the scheduler's signals and decision; the learned threshold after a deep pass |
| `light`, `extract`, `light_done` | the light pass: pending sessions; per session, proposed, applied and rejected operations |
| `deep`, `verify_notes`, `verify`, `pages`, `skills`, `core`, `deep_done` | the deep pass, step by step (`core` carries the new injected context) |
| `deep_submitted`, `deep_waiting`, `verify_batch`, `deep_batch_failed` | a scheduled deep pass through the Batch API: sent, still out, its results applied, or failed |
| `index` | the vector index update |
| `saver` | after the reply: the memory saver's decision (`memory`, below) |
| `meter` | dreaming: every model and embedding request the update made, with tokens |

The answer's events are also stored: `GET /v1/users/{user_id}/answers/{answer_id}` returns them as `pipeline`.

```bash
curl -N -X POST $BASE/v1/users/alice/sessions/today/messages/stream -H "$H" -d '{"content": "When is the Atlas launch?"}'
```

## Responses worth knowing

**Answers** (`/ask`, and inside `/messages`):
- `answer`: what the user sees.
- `claims`: every fact about past interactions, each with `turn_ids`.
- `removed`: statements the provenance check dropped, with a `reason` (for example "cited turns do not
  support it" or "uncited claim about the past").
- `abstained`: true when memory did not support an answer.
- `meter`: what the answer cost. `requests` counts chat-model API requests, so an answer that searched
  memory again counts twice; `input_tokens` is the whole prompt, of which `cached_input_tokens` came from the
  prompt cache; `output_tokens` includes `reasoning_tokens`; `embedding_requests` and `embedding_tokens`
  cover embeddings. `calls` lists each step (`answer`, `ground`, `compact`) with its model, requests and
  tokens. Stored with the answer, so `GET .../answers/{answer_id}` returns it in `record.meter`.

**Messages** also return:
- `user_turn_id` and `reply_turn_id`: the logged turns.
- `memory`: what of this chat is not saved to memory yet (`unsaved_turns`, `unsaved_exchanges`,
  `unsaved_tokens`), whether a save of the user is queued or running (`saving`, `job_id`: poll
  `GET /v1/jobs/{id}`; a `save` job's result has the runs and their `meter`), why the saver decided what it
  did (`reason`), the mode, and `idle_save_in_seconds` (when the idle sweep will have saved the chat). The
  saver saves a chat after 8 unsaved exchanges or ~3,000 unsaved tokens, chats the user moved away from, and
  chats idle for 5 minutes (`AGENT_MEMORY_SAVE_*`).
- `compaction`: whether this message compacted the session, how many turns the summary now stands in for,
  and how many recent turns were sent verbatim.
- `thread`: the message's topic routing (as in the `thread` step, above), the answer's `label` (which may
  have moved the message to another thread), whether the prompt showed only the current thread
  (`threads_in_prompt`), which threads were left out (`hidden`) and which the model opened (`opened`). `null`
  with `AGENT_MEMORY_THREADS=0`.

**Sessions** (`GET .../sessions/{id}`) also return `threads` (each thread's id `T1`…, title and turn ids; one
until the chat is long enough to route), `compactions` (with several threads, the latest summary of each:
every thread is compacted on its own; `compaction` and `context` are the current thread's, and say which in
`thread`), `memory` (as above) and `cache`: seconds since the last turn,
the prompt cache's lifetime (`AGENT_MEMORY_CACHE_TTL_SECONDS`), whether it has `likely_expired`, and
`prefix_tokens`, about how many tokens precede the next message (re-cached in full once the cache expired).

**Dreaming:**
- Synchronous calls return the run stats: notes added or superseded, relations, verified or corrected
  notes, pages, skills proposed or activated, and the injected-context version. `auto` mode also returns
  the scheduler's decision and its learned threshold.
- `meter`: the same totals as an answer's, for the whole update (passes and vector index). Each run also
  carries its own model calls in `calls`, and `summary.model_requests`.
- `background: true` returns a `Job`. Poll `GET /v1/jobs/{id}` until `status` is `succeeded` or `failed`.
- `auto` mode with `AGENT_MEMORY_DEEP_BATCH_API=1` may return `decision.batch`: the deep pass was sent to the
  Batch API (`state: sent`) or one is still out (`state: waiting`). `GET .../dream/runs` lists `batches`
  (newest first: `submitted`, `applying`, `applied` or `failed`) and `batch_api`.
- Job status is held in memory and lost on restart. The work itself is not lost, because it is written to
  the database, and an interrupted run is picked up by the next one.

## Design notes

- **Separate API schemas** (`api/schemas.py`) carry requests, envelopes and pagination, so internals can
  change without breaking clients. Stable domain records (notes, pages, skills, relations) are returned as
  they are.
- **One `MemorySystem` per request**, with its own SQLite connection, built around shared and thread-safe
  model and embedding clients. Clients are created on first use, so read-only endpoints work without an API
  key.
- **Endpoints are synchronous functions.** Model calls block, and FastAPI runs synchronous handlers in its
  thread pool, which suits SQLite's one-connection-per-thread rule.
- **For production:**
  - put a durable queue (Redis, SQS) behind `JobManager`;
  - put the API behind a gateway that terminates TLS and rate-limits;
  - replace the single API key with per-tenant credentials mapped to `user_id`s.
