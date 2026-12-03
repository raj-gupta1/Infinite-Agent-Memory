# DESIGN: Infinite Agent Memory

## 1. Problem

An agent is more useful when it can use what a user told it in earlier sessions. Replaying the whole history
on every request stops working as the history grows: it gets expensive and eventually exceeds the context
window. A memory layer has to decide what to keep, keep it current as facts change, and bring the right part
back for each request, within a token budget. Every claim it makes about the past must be checkable against
what was actually said.

## 2. Architecture

![Architecture](docs/agent-memory-architecture.svg)

The design follows the four-layer memory hierarchy from Anthropic's research post
[The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory). It adds a
**Dreaming agent**: an offline job that maintains the layers between sessions. Everything lives in one SQLite
file (`.memory/memory.db`), scoped by `user_id`.

| Layer | Holds | Written by | Read by |
|---|---|---|---|
| **Transcripts** | Every turn, append-only, with session dates. Ground truth | Ingestion, live chat | Retrieval (BM25 + vectors), dreaming |
| **Memory notes** | Atomic facts, preferences, events, plans. Each cites its source turns and carries a validity window, a confidence flag and a version history | Dreaming (add, supersede, confirm, retract); the agent via `memory_write` (unconfirmed) | Retrieval (BM25 + vectors), page and core compilation |
| **Wiki pages** | One page per entity with at least two notes, citing note ids | Dreaming (deep pass) | Retrieval (BM25 + vectors) |
| **Memory graph** | Entities (with aliases) and dated relations such as `user --has_daughter--> Priya`. Each relation belongs to a note and copies its source turns | Dreaming (light pass, in the same call as the notes); retired when its note is superseded or retracted | Retrieval (BM25 seeds + a walk of one or two links) |
| **Procedural memory (skills)** | Procedures for kinds of requests: built-in `SKILL.md` files, plus skills learned per user from rule and preference notes. Versioned; learned ones cite their notes | Dreaming (deep pass), gated; people via `skills approve` | The answer agent: index in the prompt, bodies via `load_skill` |
| **Injected context** | A briefing of about 2K tokens: profile, standing preferences, ongoing state, an index of pages. Versioned | Dreaming only, between sessions | Every answer, as a cached prompt block |

### Data flow

1. **Ingest.** Sessions arrive as JSON or JSONL, or turn by turn in a live chat, and are appended to the
   transcripts. Re-ingesting is a no-op. A different turn under an existing id is refused.
2. **Light dreaming (session end, or after each reply in the console).** For each unprocessed session (or
   one that gained turns since it was processed, in which case only the new turns are read), the model reads the turns and the existing
   notes they may touch. It proposes operations: `add`, `supersede`, `confirm`, `retract`. Plain-code staging
   drops any operation whose sources are not turns of that session, that contains a credential, or that
   references an unknown note. Survivors commit in one transaction, with a version snapshot of every change.
3. **Deep dreaming (when the scheduler says it is due).**
   - Notes marked unconfirmed (weak lexical support, or written in-session) are verified against their source
     turns. Each is confirmed, corrected or retracted.
   - Wiki pages are rebuilt for entities whose notes changed.
   - The injected context is recompiled within its budget. It is rewritten only if the text changes.
4. **Answer (retrieval-augmented generation).** For each message, hybrid retrieval searches notes, pages and
   turns, each two ways:
   - BM25 keyword search (SQLite FTS5);
   - cosine similarity over `text-embedding-3-small` vectors.

   The memory graph adds one more ranking: relations within two links of the entities the message mentions,
   each pointing to its note and source turns. All rankings of each layer are fused by reciprocal rank fusion. Note hits expand to the turns they
   cite and are merged with direct turn hits the same way, then cut to an evidence budget.

   The model sees the injected context and that evidence, and may call `memory_search` for more. In a live
   chat it may also call `memory_write`. It returns an answer plus claims, each citing turn ids.
5. **Provenance check and record.** Code removes any claim that cites nothing, or cites a turn the model was
   not shown. The answer is stored with its evidence, so `agent-memory trace` can show every claim next to the
   turn it rests on.
6. **Trace.** Every step above emits a trace event as it runs: the compaction decision, each search signal's
   ranking, the fused evidence and its token budget, the prompt blocks in cache order, tool calls, the
   model's raw segments and usage, each provenance verdict, and the answer. Dreaming does the same: the
   scheduler's decision, each extracted session (proposed, applied and rejected operations), each deep-pass
   step and the index update. The events are stored with the answer as its pipeline and can be streamed live.

### Around the memory core

Three parts sit outside the memory layers and use them only through their public interfaces:

| Part | What it is | Why it is separate |
|---|---|---|
| **Tracing** (`tracing.py`) | A `Trace` object passed optionally through the answer and dreaming paths. Without one, the answer path records events into a private trace and stores them; dreaming records nothing | Watching must never change behaviour. A broken listener is dropped, and the pipeline carries on |
| **Delivery** (`api/`, `ui/`) | The HTTP API, server-sent events for the `/stream` endpoints, and a web console that is a plain client of that API | The console shows only what the server reports, so it can't drift from the real pipeline |
| **Evaluation** (`eval/`) | LongMemEval runs: systems, judge, metrics, reports (see [EVAL.md](EVAL.md)) | It drives the system through `MemorySystem` like any other caller, and builds one memory per question in its own file |

## 3. Key choices and why

**Transcripts are the ground truth, and they are never rewritten.**
- Provenance has to point at something that cannot drift.
- Corrections need an original to correct against. The Anthropic post's Pokémon example shows a wrong note
  being fixed by re-reading the transcript.
- Benchmark turn ids are kept as-is, so citations can later be scored against gold evidence.

**Notes change through operations, not rewrites.**
- A changed fact supersedes the old note. The old note gets `valid_to` and `superseded_by` and stays
  searchable as history.
- This serves both "what is the current state" and "what was it before" questions.
- It also leaves an audit trail (`agent-memory note N5`).
- A rolling summary would lose exactly this information.

**Retrieval returns turns, and notes act as an index into them.**
- Notes are compact and easy to match. Turns are what a claim can cite.
- Expanding note hits to their source turns gives the model verifiable evidence.
- Direct turn search alongside catches whatever dreaming failed to extract. Extraction recall is never 100%,
  so this hedge matters.

**A small injected context, rewritten only between sessions.**
- Injected memory costs tokens in every session, and a wrong line in it is repeated everywhere. The Anthropic
  post makes the same point, and Claude Code caps `MEMORY.md` the same way.
- Keeping it fixed during a session also keeps it byte-identical, so it is served from the prompt cache.

**Cache-ordered prompts.**
- Every request is laid out from most to least stable: frozen route instructions, then the user's injected
  context, then volatile evidence and the question.
- OpenAI caches matching prompt prefixes automatically, and a stable `prompt_cache_key` per prefix routes
  repeat requests to the same cache. The Claude backend marks the same two blocks as explicit cache
  breakpoints.
- Nothing variable (dates, ids, retrieved text) enters the system prompt.
- `docs/ARCHITECTURE.md` section 6 works through the cost: about 88% less input cost per 30-turn session.

**Dreaming proposes; plain code disposes.**
- The model does the judgement work.
- Selecting work, validating sources, scanning for secrets, enforcing the budget and committing versions are
  deterministic code.
- A model mistake therefore cannot write an unsourced note, a credential, or a note for another user.

**Dreaming is scheduled by memory debt, and the schedule learns per user.**
- The light pass runs after every session: it costs one call and keeps notes current.
- The deep pass costs more, so it runs when debt reaches a threshold. Debt is sessions since the last deep
  pass, plus 0.5 × unconfirmed notes, plus 0.1 × notes changed since then.
- After each deep pass the threshold adapts to its correction rate:
  - over 20% of checked notes corrected or retracted: memory drifts for this user, so the threshold is
    multiplied by 0.7 (dream sooner);
  - under 5%: deep passes are wasted, so it is multiplied by 1.3 (dream later);
  - always within bounds.
- A fixed policy ("every N sessions") is available as a baseline.
- The Anthropic post leaves cadence open and suggests tuning it, for example by how often memories are
  accessed. Online adaptation handles drift. The starting threshold and the weights are hyper-parameters,
  tuned on the evaluation's dev split.

**Procedural memory is learned, but only kept when it helps.**
- **Learned:** the deep pass turns rule and preference notes into skills, for example vegetarian plus grams
  becomes a recipe-suggestions skill.
- **Gated:** a skill goes live only after a replay test. The user's own past requests are answered with and
  without it, and a judge compares the replies against the rules the skill came from, with the A/B order
  alternating to cancel position bias. This implements the "eval-gated" step the original design left
  abstract. A skill that cannot win stays out of every future prompt.
- **Cheap in context:** only skill names and descriptions sit in the cached prompt blocks; bodies load on
  demand.

**A memory graph next to the wiki pages, inside the same SQLite file.**
- **What it adds:** reasoning, more than speed. Per-user lookups were already milliseconds. Links let
  retrieval cross sessions: "my daughter" leads to a `has_daughter` relation, then to Priya, then to the turn
  about her kindergarten date, which shares no words with the question (`tests/test_graph.py`).
- **Time and provenance:** relations carry validity windows and their note's provenance, and retire with it.
- **Cost:** the light pass emits relations in the call it already makes, so no extra model call.
- **Storage:** two tables and a bounded breadth-first walk, which caps relations per node so the "user" hub
  doesn't flood results. A separate graph database would add a service and split persistence for no gain at
  this size.
- **Evaluation:** pages only, graph only, and both are compared before deciding what stays.

**An HTTP API that adds no state of its own.**
- The FastAPI service (`api/`) is a thin layer over the same `MemorySystem` the CLI uses.
- Each request gets its own database connection around shared model clients. All state, including live
  sessions and compaction summaries, is in the SQLite file, so restarts and multiple workers are safe.
- Resources are scoped by user with ownership checks, errors are RFC 7807, and destructive calls default to
  dry runs.

**Modular by component.**
- Each architecture component is its own package: `storage` (one repository per layer), `ingestion`, `llm`,
  `embeddings`, `retrieval`, `dreaming` (one module per step), `agent`.
- Each depends only on `domain` types and on interfaces (`LLM`, `Embedder`, `DreamPolicy`).
- A single composition root (`app.py`) wires concrete implementations from settings.
- Backends, retrieval modes and policies change by configuration. Tests inject fakes through constructors.

**Prompts say what memory is for, not how to use it.** The Anthropic post reports that a prescriptive rule
("record only failures") cut a frontier model's memory gain. The extract, verify, page, core and answer
prompts state the purpose and leave salience to the model.

**SQLite with FTS5 for keywords, vectors in the same file, exact search in numpy.**
- One file, no services, transactions. The store survives restarts by construction and can be inspected with
  any SQLite client.
- BM25 catches exact names, ids and dates. Embeddings catch paraphrase ("what sport am I preparing for?"
  versus "I'm training for a half marathon"). Neither alone is enough, so retrieval fuses both.
- Vectors are cached by model and content hash, so identical text is embedded once across users and runs.
  The index is synced incrementally before a search, so only new or changed items are embedded.
- Search is an exact cosine scan in numpy rather than an approximate index or a separate vector database.
  Per-user memory is hundreds to tens of thousands of items, so a scan takes milliseconds, results are
  deterministic, and there is one store to persist and back up. Past a few hundred thousand items per user, an
  ANN index (`sqlite-vec`, pgvector) becomes worth its complexity.

**Our own agent loop behind a provider-neutral interface.** A hosted memory product would hide exactly what
this project is meant to design and evaluate. Every model call goes through one `structured()` function with
strict JSON-schema output and per-route usage logging (including cached tokens). That makes runs reproducible
and lets the provider change without touching memory logic. OpenAI is the default; Claude is an alternative
backend.

## 4. Provenance

The rule: every fact about past interactions that reaches the user is backed by a source turn.

- **Notes:** every note row links to its source turns in `note_sources`. The store refuses a note that cites
  no existing turn. Graph relations and learned skills inherit their notes' sources.
- **Answers are written as segments.** The model returns its reply as segments, each marked `memory` (must
  cite turn ids) or `general` (greetings, reasoning, general knowledge). The user sees only the segments that
  pass the checks below, joined in order. No uncited past fact can ride along in free prose.
- **Structural check (code).** A memory segment must cite at least one turn, and only turns the model was
  shown: retrieved evidence, turns behind the injected context, turns found by `memory_search`, and the live
  session.
- **Grounding check (one extra model call; `AGENT_MEMORY_VERIFY_CLAIMS`).** It asks whether the cited turns
  actually say what each memory segment says, and whether any general segment is really an uncited claim
  about the past. Failing segments are removed.
- **Abstention.** If every fact about the past fails, the reply becomes an abstention. Removed segments and
  their reasons stay in the answer record.
- **`agent-memory trace <id>`** prints, for each claim:
  - the cited turns, with their session and date;
  - the notes derived from those turns, with their status;
  - a lexical support score;
  - every removed statement with its reason;
  - the grounding verdicts and tool calls.

**Limitations:**
- The grounding check is itself a model judgement. It is reported and inspectable, not infallible.
- Citation precision and recall against benchmark gold evidence will measure how often it is right.

## 5. Tradeoffs

| Choice | Gain | Cost |
|---|---|---|
| Extract notes per session (light pass) | Small, current, searchable facts; changes become supersessions | One model call per session at ingestion time |
| Keep and search raw turns too | Robust to extraction misses; citable evidence | More tokens per answer than notes alone |
| Remove unsupported claims | Hard provenance guarantee | Occasionally drops a correct claim the model failed to cite |
| Hybrid BM25 + vectors | Exact terms and paraphrase both retrieved | One embedding call per new item and per query; requires `OPENAI_API_KEY` (BM25-only mode works without it) |
| Exact numpy scan, no ANN index | Deterministic, no extra service | Linear in items per user; fine at this scale, revisit past ~10^5 items |
| Injected context fixed for a session | Cache hits; no mid-session drift | New facts reach it only at the next session. In-session they are reached through retrieval |
| One strong model for every route | Best judgement for extraction and verification | Cost. The model is configurable per environment (`AGENT_MEMORY_MODEL`); a cheaper model for dreaming is a planned experiment |

## 6. Failure modes

- **Extraction misses or merges facts.** Mitigation: direct turn retrieval. To be measured by ablation
  (notes-only versus hybrid).
- **Wrong supersession.** A note gets replaced by a fact about a different entity. Mitigations: the old note
  remains as history, the operation is versioned, and the deep pass re-checks unconfirmed notes.
- **Entity fragmentation.** "Mom" and "my mother" become separate entities. The extract prompt is shown the
  existing entity names to reuse. There is no merge step yet.
- **Temporal errors.** A relative date is resolved against the wrong session date. Every note keeps
  `observed_at`, and evidence turns are always dated.
- **Long live sessions.** When a session's turns pass `AGENT_MEMORY_HISTORY_BUDGET`, the older ones are
  compacted into a running summary whose every line cites its turns, and the newest turns stay verbatim.
  - The summary is folded in incrementally and stored per session.
  - The compacted turns stay citable and retrievable.
  - A failed summary call falls back to a recent-turns window.
  - The risk is a summary that drops a detail. The original turns remain, so retrieval can still bring it
    back.
- **Evidence budget.** On very long histories the budget can drop the turn that matters. The budget is a
  config knob, and the tool loop gives the model a second search.
- **Prompt injection through transcripts.** Turn text is shown as quoted data in user content. It never enters
  the system prompt, and tools can only read or append memory for the same user.
- **Cost of dreaming on long histories.** One call per session plus deep-pass calls. Mitigations: incremental
  passes (processed sessions are skipped), a deep pass only when due, deep-pass model calls run in parallel,
  users processed in parallel, and caching. A batch API is planned for offline runs.
- **Forgetting.** `agent-memory forget` deletes a session or user and cascades through notes, relations,
  pages, injected context, skills, answer records and vectors in one transaction. A note that cites a
  forgotten turn is deleted even if it also cites surviving ones, and the surviving sessions are re-queued so
  dreaming re-derives what they still support. An answer record that stated something from a forgotten turn
  (a claim or segment cites it) is deleted; other records are kept with the forgotten ids scrubbed from their
  evidence lists and trace. Replies already logged in other sessions keep their text: transcripts are never
  rewritten, so forget those sessions too, or the whole user.
- **The offline stub is not a model.** It exists so tests and demos run without a key. It is never used for
  reported numbers.

## 7. Status and next steps

**Done:** ingestion, persistence across restarts, light and deep dreaming with staging, hybrid retrieval,
answers with enforced claim-level provenance, `trace`, and a live chat with `memory_write`. OpenAI (default)
and Claude backends. Hybrid BM25 + vector retrieval (`text-embedding-3-small`). Learned dreaming schedule. Temporal memory graph. Procedural memory with a replay gate. Segment-level provenance with a grounding
check. In-session compaction with cited summaries. Forgetting with full cascade. Scripted walkthrough (`scripts/demo.py`).
HTTP API (FastAPI, `docs/API.md`). Pipeline tracing with live streaming (server-sent events). A web console
that shows every step as it runs. The evaluation pipeline on LongMemEval: no-memory, full-context and
vector-RAG baselines, five ablations, the official judge prompts with `gpt-5.5`, citation scoring against
gold evidence, paired significance tests, resumable runs and reports rebuilt from raw outputs
(`EVAL.md`), now also LoCoMo, with Mem0 run in the same harness as a competitor and the
runs startable from the console. Tests: 135, all offline, plus 25 browser tests of the console
(`tests/test_console_ui.py`, headless Chromium) that pin down what each profile shows and the main flows.

**Next:**
1. **Run the evaluation with a real model** (needs an API key): LoCoMo first (about 9.7M input tokens for 200
   questions, five systems including Mem0), then LongMemEval (about 20M for 60 questions). Write the results into
   `EVAL.md`.
2. The remaining evaluation variants: a periodic-summary baseline, and ablations for the injected context
   alone, tool search, and the fixed vs adaptive schedule.
3. Deep dreaming through a batch API.
4. Entity merging.
5. Re-extraction after forgetting reconciles against existing notes; measure how often it duplicates them.

## 8. Proposed: batched saving and a leaner answer (awaiting approval)

Status: **designed, not built.** This is the next step of the cost plan in
[docs/LLM-CALLS.md](docs/LLM-CALLS.md) (sections 3.1 and 3.2). The call meter, built in the
previous step, shows each saving as it lands.

### The new flow

Highlighted boxes change; everything else works as it does today.

```mermaid
flowchart TB
  MSG["User message"] --> LOG["Log turn (transcripts, append-only)"]

  subgraph WAIT["While you wait: 1–2 model calls (today 2–4)"]
    direction TB
    LOG --> RET["Retrieve: BM25 + vectors + graph, fused<br/>(1 embedding request, cached)"]
    RET --> PROMPT["Prompt, stable prefix first:<br/>instructions + built-in skills IN FULL (cached)<br/>+ learned-skills index + injected context<br/>+ session + evidence"]
    PROMPT --> ANS(["Answer, main model<br/>AT MOST 1 extra memory_search round<br/>load_skill only for learned skills"])
    ANS --> CHECK["Structural check (code)"]
    CHECK --> GROUND(["Grounding check, SMALL MODEL"])
    GROUND --> REPLY["Reply + call meter"]
  end

  ANS -.->|"'remember that…': memory_write, saved at once"| NOTES[("Memory notes")]
  REPLY --> SAVER{"MEMORY SAVER (code, no model):<br/>unsaved exchanges and tokens per chat"}

  subgraph BG["Background: nobody waits"]
    direction TB
    SAVER -->|"8 exchanges or ~3,000 tokens"| LIGHT
    IDLE["IDLE 5 MIN (sweep every 60 s)"] --> LIGHT
    SWITCH["MESSAGE IN ANOTHER CHAT:<br/>saves the chat you left"] --> LIGHT
    NOW["SAVE NOW button or API;<br/>demo profile: every reply"] --> LIGHT
    START["SERVER START: leftovers"] --> LIGHT
    LIGHT(["Light pass, main model:<br/>1 CALL PER BATCH, one save per user at a time,<br/>reads only turns after the LAST TURN SAVED"])
    LIGHT --> NOTES
    LIGHT --> SCHED{"Scheduler: memory debt<br/>vs learned threshold"}
    SCHED -->|"due"| DEEP(["Deep pass: verify, pages,<br/>skills, injected context"])
    LIGHT --> IDX["Index new notes"]
  end

  classDef changed fill:#e8ecfb,stroke:#2f48c4,stroke-width:2px,color:#141922
  class PROMPT,ANS,GROUND,SAVER,IDLE,SWITCH,NOW,START,LIGHT changed
```

### What changes

| Part | Today | Proposed |
|---|---|---|
| Built-in skills (3 `SKILL.md`, ~500 tokens) | Index in the prompt; bodies via `load_skill`, one extra round each time | Bodies in the frozen, cached instructions. `load_skill` is offered only when the user has learned skills |
| Extra search rounds | up to 2 (`AGENT_MEMORY_MAX_TOOL_ROUNDS=2`) | up to 1 |
| Grounding check | main model | small model (`AGENT_MEMORY_SMALL_MODEL`: `gpt-5.4-mini` on OpenAI, `claude-haiku-5-5` on Claude). Still a separate, independent call |
| When memory is saved | the console runs dreaming after every reply | the server's **memory saver** decides; see triggers below |
| "Already saved" marker | a timestamp taken when the save *finishes* | the index of the **last turn the save read** |
| Console, "You" profile | "Updating memory…" after every reply | "3 exchanges not saved yet · Save now"; becomes "Remembered: … · 1 call" when a save runs |
| Console, demo profile | saves after every reply | unchanged (the showcase is watching memory change) |

### Memory saver

A small component in plain code (no model), `dreaming/saver.py`, owned by the server runtime.

| Trigger | Condition | Where it is checked |
|---|---|---|
| Enough conversation | ≥ 8 unsaved exchanges, or ≥ ~3,000 tokens of unsaved turns, in one chat | after each reply |
| Idle | last turn older than 5 minutes and ≥ ~200 unsaved tokens | a sweep every 60 s |
| Switched chats | the user sends a message in another chat; the chats they left are saved (≥ ~200 unsaved tokens) | after each reply |
| Save now | the user asks (button, or `POST .../sessions/{id}/end`) | on request |
| Server start | leftovers from before a restart | the first sweep |
| "Remember that…" | saved at once by `memory_write` inside the answer | unchanged |

A save runs the existing scheduler in the background (light pass, then the deep pass when memory
debt says it is due), so the deep pass keeps its learned schedule. One save per user runs at a time; a
trigger that fires during a save is picked up by the next check. Small leftovers (under ~200 tokens,
such as "thanks!") wait until they grow or the next session starts.

Settings: `AGENT_MEMORY_SAVE_MODE` = `batched` (default), `every_reply` (today's behaviour, server-side)
or `manual`; `AGENT_MEMORY_SAVE_AFTER_EXCHANGES=8`, `AGENT_MEMORY_SAVE_AFTER_TOKENS=3000`,
`AGENT_MEMORY_SAVE_IDLE_SECONDS=300`, `AGENT_MEMORY_SAVE_MIN_TOKENS=200`.

### Why batching does not hurt answers

- The chat being saved is already in the prompt, so nothing is lost while its turns wait.
- Extraction that sees several exchanges at once has the whole arc ("moving to Pune… actually
  Bangalore") instead of fragments, so it writes fewer notes that later need correcting.
- Facts the user explicitly asks to keep are saved at once.

The cost: a fact from chat A is searchable from chat B only after chat A is saved, which happens at the
latest when the user sends a message in chat B (the switched-chats trigger), so in practice before B's
next answer after that. Explicit "remember that…" facts are available everywhere at once.

### Data model

`processed_sessions` gains `upto_idx`, the last turn index the light pass read (schema v7; the column is
added on open). Today the marker is the time the save finished, so a turn logged *while* a background
save runs would be skipped for good. With batching, that becomes likely, so the fix is part of this
change. Rows from before the change keep working through their timestamp until their next save.

### API

- `MessageResult` gains `memory`: `{unsaved_exchanges, unsaved_tokens, saving, job_id}`. `job_id` is set
  when this reply started a save; poll `GET /v1/jobs/{id}` for its result (with its call meter).
- `GET .../sessions/{id}` gains the same `memory` state, so a reopened chat shows it.
- `POST .../sessions/{id}/end` stays the "save now" call; nothing is removed.

### Effect

| | Today | Proposed |
|---|---|---|
| Calls while you wait | 2–4 on the main model (worst 5) | 1–2: answer (main) + grounding (small) |
| Background calls | 1 light pass per reply | about 1 per 8 exchanges, or 1 per chat left idle |
| Prompt | skills index | + ~500 cached tokens of built-in skill text |

Evaluation note: the `ours` system answers through the same path, so its numbers will reflect one
search round and a small-model grounding check. Earlier results (5 questions) used two rounds and the
main model.

### Risks

| Risk | Mitigation |
|---|---|
| A multi-hop question needed a second search | Measured with the call meter and the eval's multi-hop questions; `AGENT_MEMORY_MAX_TOOL_ROUNDS=2` restores it |
| The small model is a weaker grounding judge | It checks one claim against its cited turns, a narrow task; `AGENT_MEMORY_SMALL_MODEL` can be set to the main model |
| A save fails in the background | Turns stay unsaved and the next trigger retries; the console shows "Memory update failed" with the reason |
| Server stops mid-save | Nothing is half-written (one transaction per session); the start-up sweep picks it up |

### Tests (all offline, no API spend)

Saver triggers (count, tokens, idle, switch, start-up, manual), one save per user, turns logged during a
save are saved next time, the small model is used for `ground` only, built-in skills inlined and
`load_skill` hidden without learned skills, one tool round; console: pending pill, Save now, demo
profile unchanged.
