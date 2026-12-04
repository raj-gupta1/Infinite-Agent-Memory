# DESIGN: Infinite Agent Memory

## 1. Problem

An agent is more useful when it can use what a user told it in earlier sessions. Replaying the whole history
on every request stops working as the history grows: it gets expensive and eventually exceeds the context
window. A memory layer has to decide what to keep, keep it current as facts change, and bring the right part
back for each request, within a token budget. Every claim it makes about the past must be checkable against
what was actually said.

## 2. Architecture

![Architecture](docs/agent-memory-architecture.svg)

How much each message costs, and when a chat is saved to memory, is described in
[section 8](#8-cost-per-message-and-when-memory-is-saved): the call meter, the leaner answer path, the memory
saver and the idle notice. How a long chat keeps unrelated topics out of the prompt, and how the deep pass got
cheaper, is in [section 9](#9-topic-threads-and-the-batched-deep-pass). How each topic is compacted on its own,
and how dreaming turns topics into episodes and links them across chats into storylines, is in
[section 10](#10-compaction-per-topic-and-storylines).

The design follows the four-layer memory hierarchy from Anthropic's research post
[The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory). It adds a
**Dreaming agent**: an offline job that maintains the layers between sessions. Everything lives in one SQLite
file (`.memory/memory.db`), scoped by `user_id`.

| Layer | Holds | Written by | Read by |
|---|---|---|---|
| **Transcripts** | Every turn, append-only, with session dates. Ground truth | Ingestion, live chat | Retrieval (BM25 + vectors), dreaming |
| **Memory notes** | Atomic facts, preferences, events, plans. Each cites its source turns and carries a validity window, a confidence flag and a version history | Dreaming (add, supersede, confirm, retract); the agent via `memory_write` (unconfirmed) | Retrieval (BM25 + vectors), page and core compilation |
| **Wiki pages** | One page per entity with at least two notes, citing note ids; its history told storyline by storyline | Dreaming (deep pass) | Retrieval (BM25 + vectors) |
| **Episodes and storylines** | An episode per topic thread of each chat (a title, its turns, through them its notes); storylines link episodes on the same topic across chats | Dreaming: the light pass names episodes in the call that extracts notes; the deep pass links them (no model call) | Wiki page compilation; the console's Memory page |
| **Memory graph** | Entities (with aliases) and dated relations such as `user --has_daughter--> Priya`. Each relation belongs to a note and copies its source turns | Dreaming (light pass, in the same call as the notes); retired when its note is superseded or retracted | Retrieval (BM25 seeds + a walk of one or two links) |
| **Procedural memory (skills)** | Procedures for kinds of requests: built-in `SKILL.md` files, plus skills learned per user from rule and preference notes. Versioned; learned ones cite their notes | Dreaming (deep pass), gated; people via `skills approve` | The answer agent: built-in skills in full in the cached instructions; learned skills as an index in the injected block, bodies via `load_skill` |
| **Injected context** | A briefing of about 2K tokens: profile, standing preferences, ongoing state, an index of pages. Versioned | Dreaming only, between sessions | Every answer, as a cached prompt block |

### Data flow

1. **Ingest.** Sessions arrive as JSON or JSONL, or turn by turn in a live chat, and are appended to the
   transcripts. Re-ingesting is a no-op. A different turn under an existing id is refused.
2. **Light dreaming (when the memory saver saves a batch).** After each reply, the memory saver (plain code)
   decides whether to save: a chat with 8 unsaved exchanges or ~3,000 unsaved tokens, chats the user moved
   away from, and chats idle for 5 minutes are saved in the background; "save now" and ingestion run it at
   once ([section 8](#8-cost-per-message-and-when-memory-is-saved)). For each chat to save, the model reads the
   turns after the last turn saved and the existing notes they may touch. It proposes operations: `add`, `supersede`, `confirm`, `retract`. Plain-code staging
   drops any operation whose sources are not turns of that session, that contains a credential, or that
   references an unknown note. Survivors commit in one transaction, with a version snapshot of every change.
   The same call names the chat's episodes: one per topic thread, each with a short title
   ([section 10](#10-compaction-per-topic-and-storylines)).
3. **Deep dreaming (when the scheduler says it is due).**
   - Notes marked unconfirmed (weak lexical support, or written in-session) are verified against their source
     turns, ten notes per call. Each is confirmed, corrected or retracted. A deep pass the scheduler starts can
     send these calls through the OpenAI Batch API instead (opt-in; [section 9](#9-topic-threads-and-the-batched-deep-pass)).
   - New episodes are linked into storylines across chats by embedding similarity (no model call).
   - Wiki pages are rebuilt for entities whose notes or storylines changed, five entities per call; each page
     tells its history storyline by storyline.
   - The injected context is recompiled within its budget. It is rewritten only if the text changes.
4. **Answer (retrieval-augmented generation).** In a live chat, the message is first put into a topic thread
   of the chat (no model call): once a chat is long and has several topics, only the current topic's turns go
   into the prompt (a long topic compacted on its own), and the search query is the message plus the previous message of its thread
   ([section 9](#9-topic-threads-and-the-batched-deep-pass)). Hybrid retrieval then searches notes, pages and
   turns, each two ways:
   - BM25 keyword search (SQLite FTS5);
   - cosine similarity over `text-embedding-3-small` vectors (hits below a similarity floor are dropped, so
     small talk can retrieve nothing).

   The memory graph adds one more ranking: relations within two links of the entities the message mentions,
   each pointing to its note and source turns. All rankings of each layer are fused by reciprocal rank fusion. Note hits expand to the turns they
   cite and are merged with direct turn hits the same way, then cut to an evidence budget.

   The model sees the instructions (with the built-in skills in full), the injected context and that
   evidence, and may make one more tool round: `memory_search` for more evidence, `load_skill` for a learned
   skill, or, in a live chat, `memory_write` ("remember that…", saved at once). It returns an answer plus
   claims, each citing turn ids.
5. **Provenance check and record.** Code removes any claim that cites nothing, or cites a turn the model was
   not shown; then the grounding check, on the small model, removes claims their turns do not support. The
   answer is stored with its evidence and its call meter, so `agent-memory trace` can show every claim next to the
   turn it rests on.
6. **Trace.** Every step above emits a trace event as it runs: the compaction decision, each search signal's
   ranking, the fused evidence and its token budget, the prompt blocks in cache order, tool calls, the
   model's raw segments and usage, each provenance verdict, and the answer. Dreaming does the same: the
   scheduler's decision, each extracted session (proposed, applied and rejected operations), each deep-pass
   step, the index update and the calls it made. After the reply, the memory saver's decision is the last
   event. The events are stored with the answer as its pipeline and can be streamed live.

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
- The light pass runs when the memory saver saves a batch (one call per chat in it) and keeps notes current.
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
- **Cheap in context:** the three built-in skills (about 500 tokens) sit in full in the frozen, cached
  instructions, so using one costs no extra round. Learned skills, which differ per user, sit as an index in
  the injected block and load on demand.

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

**Save to memory in batches, not after every reply.**
- Extraction is the one step that decides memory quality, so it keeps the main model; batching makes it
  rare (about one call per 8 exchanges instead of one per reply).
- The chat being saved is already in the prompt, so it loses nothing while its turns wait. Extraction that
  sees several exchanges has the whole arc ("moving to Pune… actually Bangalore") instead of fragments.
- What the user asks to keep ("remember that…") is saved at once through `memory_write`.
- The cost: a fact from chat A reaches chat B only once A is saved, which happens at the latest when the
  user sends a message in B.

**A small model for narrow checks only.**
- The grounding check asks one narrow question per claim (do these turns say this?), so it runs on the small
  model (`gpt-5.4-mini`, or `claude-haiku-5-5` on Claude). It stays a separate call: a model checking its
  own claims in the same call is a much weaker check.
- Answering and extraction keep the main model. The answer makes at most one extra tool round.
- Rejected: skipping the grounding check when a claim shares most words with its turn. "Priya does *not*
  start in September" shares every word with "Priya starts in September".

**Count API requests, not steps.** An answer that searches memory again is one step but two requests, each
resending the prompt. The call meter counts requests, so the numbers match the bill.

**Mark what a save read, not when it finished.** A background save can run while the chat goes on, so the
"already saved" marker is the last turn the save read. A turn logged during the save is picked up by the next
one instead of being skipped.

**Say when the prompt cache has likely expired.** Providers keep a prompt prefix cached for minutes after its
last use. A chat left idle past that (`AGENT_MEMORY_CACHE_TTL_SECONDS`, 5 minutes by default) re-sends its
whole prefix at the full input price; the console says so, like Claude Code does.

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
- **Grounding check (one extra call on the small model; `AGENT_MEMORY_VERIFY_CLAIMS`,
  `AGENT_MEMORY_SMALL_MODEL`).** It asks whether the cited turns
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
| The main model for answering and dreaming | Best judgement for extraction and verification | Cost. The model is configurable per environment (`AGENT_MEMORY_MODEL`) |
| The small model for the grounding check | A cheaper, faster check on every answer with memory claims | A weaker judge; set `AGENT_MEMORY_SMALL_MODEL` to the main model to undo it |
| Save in batches | About one extraction call per 8 exchanges instead of one per reply; extraction sees the whole arc | A chat's facts reach other chats only once it is saved (at the latest when the user moves to another chat) |
| One extra tool round | One request less per answer that searched twice | A question that needed two extra searches gets one; `AGENT_MEMORY_MAX_TOOL_ROUNDS=2` restores it |
| Built-in skills in the instructions | No `load_skill` round; cached with the instructions | About 500 more prompt tokens, read from the cache |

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
  users processed in parallel, caching, ten notes per verify call and five pages per page call, and (opt-in)
  the Batch API for scheduled deep passes.
- **A topic split that hides context the answer needs.** Routing continues the current thread whenever it is
  unsure; the answer's `topic` label moves a misrouted message from the next message on; every other topic
  stays listed in the prompt, and `open_thread` brings one back. The turns also stay retrievable.
- **Forgetting.** `agent-memory forget` deletes a session or user and cascades through notes, relations,
  pages, injected context, skills, answer records and vectors in one transaction. A note that cites a
  forgotten turn is deleted even if it also cites surviving ones, and the surviving sessions are re-queued so
  dreaming re-derives what they still support. An answer record that stated something from a forgotten turn
  (a claim or segment cites it) is deleted; other records are kept with the forgotten ids scrubbed from their
  evidence lists and trace. Replies already logged in other sessions keep their text: transcripts are never
  rewritten, so forget those sessions too, or the whole user.
- **A background save fails, or the server stops during one.** Nothing is half-written: each chat's
  operations and its "saved up to" marker commit in one transaction. The turns stay unsaved, the console says
  "Memory update failed" with the reason, and the next trigger (a reply, the idle sweep, or the sweep after a
  restart) retries. One save per user runs at a time, so two saves never read the same turns.
- **The idle notice is an estimate.** Providers do not report whether a prefix is still cached, and the
  token count is estimated (about 4 characters per token). It says "likely" for that reason.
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
runs startable from the console. A call meter under every reply and memory update. Batched saving through
the memory saver, a leaner answer path (built-in skills in the instructions, one extra tool round, the
grounding check on the small model) and an idle notice when the prompt cache has likely expired. Topic
threads in long chats, a relevance floor for vector search, and a batched deep pass with an opt-in Batch API
path for scheduled runs. Compaction per topic thread, and thread-aware dreaming: an episode per topic, linked
across chats into storylines that wiki pages tell in order. Tests: 231, all offline, plus 32 browser tests of the console
(`tests/test_console_ui.py`, headless Chromium) that pin down what each profile shows and the main flows.

**Next:**
1. **Run the evaluation with a real model** (needs an API key): LoCoMo first (about 9.7M input tokens for 200
   questions, five systems including Mem0), then LongMemEval (about 20M for 60 questions). Write the results into
   `EVAL.md`.
2. The remaining evaluation variants: a periodic-summary baseline, and ablations for the injected context
   alone, tool search, and the fixed vs adaptive schedule.
3. Check the new parts on a first paid run ([section 9](#risks-to-watch-on-the-first-real-run-1),
   [section 10](#risks-to-watch-on-the-first-real-run-2)): the Batch API flow end to end, the thread-routing
   thresholds on a real mixed-topic chat, and the storyline thresholds on real embeddings.
4. Use storylines in retrieval: when a note is found, its storyline's other episodes are candidates too.
5. Entity merging.
6. Re-extraction after forgetting reconciles against existing notes; measure how often it duplicates them.

## 8. Cost per message and when memory is saved

Status: **built.** Everything here runs offline in the tests; it has not yet been measured on a paid run.
The plan behind it, with the options considered, is in [docs/LLM-CALLS.md](docs/LLM-CALLS.md).

![Architecture](docs/agent-memory-architecture.svg)

The architecture diagram above shows these parts in place: the built-in skills in the context window, "≤ 1
extra search" on the agent, the grounding check between the agent and the output, and the memory saver that
starts the dreaming agent.

### What one message costs now

| | Before | Now |
|---|---|---|
| While you wait | 2–4 requests on the main model (worst 5) | 1–2: the answer (main model; a second request only if it searches again) and the grounding check (small model) |
| In the background | one light pass (one extraction call) after every reply | about one extraction call per 8 exchanges, or one per chat left idle or for another chat |
| Prompt | skills index; bodies by an extra round | ~500 more cached tokens of built-in skill text, no extra round |

Each reply shows its own numbers (the call meter), so every claim above can be checked on a real run.

### Path of one message

1. **Log** the user's turn (transcripts, append-only).
2. **Route** it to a topic thread of the chat: plain code, no model call; one embedding request once the chat
   is long ([section 9](#9-topic-threads-and-the-batched-deep-pass)).
3. **Retrieve** with the standalone query: BM25, vectors and the graph over notes, pages and turns, fused (one
   embedding request, cached by text).
4. **Prompt,** stable prefix first: instructions with the built-in skills in full (shared by every user,
   cached), the user's injected context and learned-skills index (cached per user), the session (compacted
   when long; with several topics, the current topic verbatim and one line per other topic), then the
   evidence and the message.
5. **Answer** on the main model, with at most one more tool round: `memory_search`, `load_skill` (learned
   skills only), `open_thread` (another topic of this chat) or `memory_write` ("remember that…", saved at once
   as an unconfirmed note). The answer also labels the message's topic.
6. **Structural check** in code, then the **grounding check** on the small model.
7. **Reply,** stored with its trace and call meter.
8. **Memory saver** (plain code) decides whether to save now; a save runs as a background job.

### Call meter

`meter.py` collects every request made for one answer or one memory update. Backends report each call
through `UsageLog.add` with the number of API requests it made (tool rounds included); embedding backends
report theirs; `parallel_map` copies the caller's context into worker threads, so parallel deep-pass steps
count. Answers store `meter`; dreaming results carry `meter` for the whole update and `calls` per run. The
console shows `2 calls · 9.8k in / 0.5k out` under each reply, with a per-step table, and the memory pill adds
what its update cost. Decision: count requests, not steps, because each tool round resends the prompt and is
billed.

### Leaner answer

| Change | Setting | Why |
|---|---|---|
| Built-in skills in full in the frozen instructions; `load_skill` offered only for learned skills | `AGENT_MEMORY_INLINE_SKILLS=1` | The three skills total ~500 tokens: cheaper to cache with the instructions than to spend a round loading one. They are the same for every user, so they belong in the block every user shares |
| At most one extra tool round (was two) | `AGENT_MEMORY_MAX_TOOL_ROUNDS=1` | The first retrieval already sees the message; a second extra search rarely adds evidence, and each round resends the prompt |
| Grounding check on the small model | `AGENT_MEMORY_SMALL_MODEL` (default `gpt-5.4-mini`, or `claude-haiku-5-5` on Claude) | A narrow yes/no per claim. It stays a separate call, independent of the answer |

Backends take a per-call `model`, so one client serves both models; each model gets its own prompt-cache key.

### Memory saver (batched saving)

`dreaming/saver.py` decides; the server's save runner (`api/runtime.py`) runs its decisions as background
jobs. The saver uses no model.

| Trigger | Condition | Checked |
|---|---|---|
| Enough conversation | ≥ 8 unsaved exchanges, or ≥ ~3,000 tokens of unsaved turns, in one chat | after each reply |
| Moved to another chat | a message arrives in chat B: chats with ≥ ~200 unsaved tokens are saved | after each reply |
| Idle | the chat's last turn is ≥ 5 minutes old and ≥ ~200 tokens are unsaved | a sweep every 60 s (also catches leftovers after a restart) |
| Save now | the user asks: the console's button, or `POST .../sessions/{id}/end` | on request |
| "Remember that…" | the answer model calls `memory_write` | at once, inside the answer |

- A save runs the scheduler for the chats in the batch: the light pass on those chats only, then the deep
  pass if memory debt says it is due. The deep pass keeps its learned schedule.
- One save per user at a time (`user_lock`): a trigger that fires during a save reports that save instead of
  starting another; whatever it wanted is caught by the next trigger. "Save now" waits for a running save.
- Small leftovers (under ~200 tokens, such as "thanks!") wait until they grow or the next session.
- Modes (`AGENT_MEMORY_SAVE_MODE`): `batched` (default), `every_reply` (the old behaviour, done by the server)
  and `manual`. Thresholds: `AGENT_MEMORY_SAVE_AFTER_EXCHANGES=8`, `AGENT_MEMORY_SAVE_AFTER_TOKENS=3000`,
  `AGENT_MEMORY_SAVE_IDLE_SECONDS=300`, `AGENT_MEMORY_SAVE_MIN_TOKENS=200`, `AGENT_MEMORY_SAVE_SWEEP_SECONDS=60`.
- The API reports the state: every reply carries `memory` (unsaved exchanges and tokens, whether a save is
  running and its job id, why the saver decided what it did, and when the idle sweep will save the chat);
  `GET .../sessions/{id}` carries the same.
- The console's "You" profile shows `1 exchange not saved to memory yet · Save now` under the latest reply,
  or "Saving to memory…" for a save the reply started, which becomes `Remembered: +2 notes · 1 call` when the
  job finishes. When the idle sweep is due, it asks the server again, so the pill updates without a reload.
  The demo profile still saves after every reply, because the showcase is watching memory change.

### The "already saved" marker (schema v7)

`processed_sessions.upto_idx` records the last turn the light pass read. Before, the marker was the time the
save finished, so a turn logged while a save was running was skipped for good. With saves in the background
that became likely, so it was fixed with this change. The column is added when an older database is opened;
rows written before it fall back to their timestamp until their next save.

### Idle notice

Like Claude Code's "Idle 10h 10m. The prompt cache has likely expired, so your next message will re-cache
about 363k tokens". `GET .../sessions/{id}` returns `cache`: seconds since the chat's last turn, the cache
lifetime (`AGENT_MEMORY_CACHE_TTL_SECONDS`, default 300: OpenAI keeps prefixes for about 5–10 minutes unused,
Claude 5 minutes), whether it has likely expired, and about how many tokens precede the next message
(instructions with built-in skills, injected context, session). The console shows the notice above the
message box once the lifetime has passed, and re-checks every 30 seconds.

### Decisions and alternatives rejected

| Decision | Alternative rejected | Why |
|---|---|---|
| Batch saving, keep extraction on the main model | Extraction on a small model | Extraction decides memory quality; after batching it is rare, so the saving would be small and the risk real |
| Separate grounding call on the small model | Grounding inside the answer call | A model checking itself in the same call is a weak check, and provenance rests on it |
| Always run the grounding check when there are memory claims | Skip it when a claim shares most words with its turn | Negations and swapped details share every word |
| Server-side saver | Console-side timers | The API and CLI get the same behaviour, and a closed browser tab still gets saved |
| Turn-index marker | Keep the timestamp and lock the chat during a save | A lock would block replies; the index costs one column |
| Keep the demo profile saving after every reply | Batch it too | The guided demo exists to show memory changing after each message |

### Risks to watch on the first real run

- **Multi-hop questions** that needed two extra searches: compare with `AGENT_MEMORY_MAX_TOOL_ROUNDS=2`.
- **Grounding on the small model**: compare its removals with the main model's on the same answers.
- **The small model's id**: `gpt-5.4-mini` is OpenAI's published small model; confirm the API accepts the
  id on the first real call.

Evaluation note: the `ours` system answers through the same path, so new results use one extra tool round and
the small-model grounding check. Results recorded before this change (docs/RESULTS.md, 5 questions) used two
rounds and the main model for grounding.

### Tests (offline)

`tests/test_meter.py`, `tests/test_lean_answer.py`, `tests/test_saver.py` (each trigger, the modes, a turn
logged mid-save is saved next time, migration of an older database, one save per user, the API flow), and
browser tests for the meter, Save now and the idle notice.

## 9. Topic threads and the batched deep pass

Status: **built.** Everything here runs offline in the tests; none of it has been measured on a paid run. The
designs it follows are [docs/CONTEXT-THREADS.md](docs/CONTEXT-THREADS.md) and
[docs/LLM-CALLS.md](docs/LLM-CALLS.md) 3.3–3.4; where the build differs from them, it says so below.

![Architecture](docs/agent-memory-architecture.svg)

In the diagram: the session slot of the context window now holds the current topic thread plus one line per
other topic, and the Dreaming agent verifies ten notes and writes five pages per call, with the Batch API for
scheduled deep passes.

### Topic threads

A chat mixes topics: a trip, then a Python error, then the trip again. Before, every recent turn went into the
prompt whatever its topic, and a follow-up such as "what about her sister?" was searched as exactly that.
Now each message of a live chat is put into a **thread** of its session (T1, T2, …), and a chat with several
threads shows the model only the current one in full.

**Routing, per message, with no model call** (`agent/threads.py`):

| Step | Rule |
|---|---|
| Short chat | Below `AGENT_MEMORY_THREADS_MIN_TOKENS` (2,000) of session text, every message continues the one thread. Nothing is embedded |
| Follow-up wording | A message that opens with "and", "also", "what about", "it", "she"… continues the current thread |
| "Back to…" | "back to", "as I said": the closest earlier thread wins if it is closer than the current one |
| Embeddings | The message's embedding against each thread's centroid (the mean of its messages). An earlier thread at ≥ 0.40 and ≥ 0.10 closer than the current one: **return**. Every thread below 0.20: **new**. Otherwise **continue** |

Unsure means continue: a wrong split hides context the answer needs, a wrong merge only adds some noise (the
old behaviour). The thresholds (`AGENT_MEMORY_THREAD_NEW_BELOW`, `_RETURN_ABOVE`, `_RETURN_MARGIN`) are
starting values, not tuned on data. A thread's centroid is kept as a running sum, so routing never re-embeds
history; when a long chat first needs a centroid, its last five messages are embedded once.

**The answer's label.** The answer's output gained a `topic` field: `same`, `new`, or `return` with a thread
id, plus a short title. It costs a few output tokens. It names threads (the console shows the name), and it
corrects routing: a message the model labels differently is moved, so the next message starts from the right
thread. In short chats the label only names the thread.

**The prompt with several threads.** The session block holds the current thread's turns after one line per
other topic: `[T1] Goa beach trip — 6 turns`. A long thread is compacted on its own
([section 10](#compaction-per-topic-thread)). The
`open_thread` tool returns another thread's turns and makes them citable. Turns of other threads are not in
the prompt, so retrieval may bring them back as evidence like any past turn. With one thread, the session
block and compaction work as before.

**Standalone search query.** Retrieval searches with the message plus the previous user message of its
thread, so a follow-up carries its antecedent. The model still sees the message as written.

**Relevance floor.** Vector hits below a cosine similarity of 0.20 (`AGENT_MEMORY_VECTOR_FLOOR`) are dropped,
so small talk can retrieve nothing instead of the top-k of everything. BM25 and graph hits are unaffected.

**Data model (schema v9).** `threads` (per session: number, title, the centroid as a running sum, its count
and embedding model) and `thread_turns` (user turn → thread). A reply belongs to the thread of its message, so
the append-only `turns` table is untouched. Chats from before v9 get one thread on their next message.
Forgetting a session removes its threads.

**What you see.** The console draws a divider where a chat starts a new topic or goes back to one ("New topic
T2 · Laptop battery", "Back to T1 · Goa beach trip"), live and when a chat is reopened. The pipeline has a
**Topic** stage with the scores and the decision. The API returns `threads` on a session and `thread` on each
message result.

**Cost.** No model call is added. One embedding request per message once a chat is long (the message alone;
retrieval embeds the standalone query). In long mixed chats the prompt gets smaller, since other topics shrink
to one line each.

**Differences from the design.** Schema v9, not v8 (v8 went to the Batch API table); a mapping table instead
of a `turns.thread_id` column, to keep transcripts append-only. Compaction per thread and thread-aware dreaming
came next ([section 10](#10-compaction-per-topic-and-storylines)).

### Batched deep pass

| Step | Before | Now | Setting |
|---|---|---|---|
| Verify | 1 call per unconfirmed note, up to 50 | 10 notes per call, up to 5 calls; notes from the same chat share a call, so shared turns are sent once | `AGENT_MEMORY_VERIFY_BATCH` (10) |
| Wiki pages | 1 call per changed entity | 5 entities per call; each page may still cite only its own entity's notes | `AGENT_MEMORY_PAGE_BATCH` (5) |

A note the reply gives no verdict for, or a batch that fails, stays unconfirmed for the next deep pass; an
entity missing from a page reply keeps its stale page. Size 1 restores one call each. `dream --plan` now also
reports `verify_calls` and `page_calls`.

### Scheduled deep passes through the Batch API (opt-in)

With `AGENT_MEMORY_DEEP_BATCH_API=1` and the OpenAI backend, a deep pass **the scheduler starts** sends its
verify calls as one batch (`/v1/responses`, 24-hour window, about half price) and returns at once. When the
results are back, a deep run applies the verdicts and then runs pages, skills and injected context directly.

- **Collected by** the server's sweep (asks every `AGENT_MEMORY_BATCH_POLL_SECONDS`, 300), the user's next
  scheduled run, or `agent-memory dream --collect --user U | --all-users` (for a cron job).
- **Safe when memory moves meanwhile:** each request records its notes' versions, and a verdict is applied only
  to a note that is unchanged, active and still unconfirmed. Others are checked by a later deep pass.
- **One batch per user at a time;** a failed or expired batch leaves its notes unconfirmed and unblocks the
  next. Two workers cannot apply the same batch (`claim()`).
- **Privacy:** direct calls are not stored by OpenAI (`store=False`), but batch files are kept until deleted,
  so the input, output and error files are deleted as soon as the results are read.
- **Data model (schema v8):** `deferred_batches`, one row per batch with its notes and their versions.
  Forgetting a user removes their rows.
- **Not covered:** "Dream now" in the console and `agent-memory dream` stay direct (someone is watching).
  The Claude backend has no batch path yet, so with it deep passes run directly.
- **Off by default** until it has run once against the real API.
- The Dreaming page shows a deep pass waiting for its batch, or how the last one ended.

### Decisions and alternatives rejected

| Decision | Alternative rejected | Why |
|---|---|---|
| Route by embeddings and cue words, corrected by the answer's label | A small model call per message to classify the topic | A call on every message for a decision the embedding and the answer's own label already make |
| Continue when unsure | Split on any drop in similarity | A wrong split hides needed context; a wrong merge is the old behaviour |
| Threads switch on only past ~2,000 tokens | Always on | In a short chat everything fits, and nothing needs embedding |
| `thread_turns` mapping table | A `thread_id` column on `turns` | The answer's label can move a message after it is logged; transcripts stay append-only |
| Batch API for the verify step only; the rest runs when results are back | Pages through a second batch too | Pages depend on the verdicts, and a second 24-hour wait for about five calls is not worth it |
| Batch API opt-in | On by default for scheduled runs | The request and result formats are tested against a fake client only |

### Risks to watch on the first real run

- **Routing thresholds** were set without data. Check the Topic stage on a real mixed chat: unwanted splits
  mean lowering `AGENT_MEMORY_THREAD_NEW_BELOW`; missed returns mean lowering `AGENT_MEMORY_THREAD_RETURN_ABOVE`.
- **The relevance floor** at 0.20 may drop weak but useful vector hits on `text-embedding-3-small`; compare
  the Search step's vector rankings with and without it (`AGENT_MEMORY_VECTOR_FLOOR=0`).
- **Batched verify quality:** one call judging ten notes may be less careful than ten calls; compare
  correction rates with `AGENT_MEMORY_VERIFY_BATCH=1` on the same notes.
- **The Batch API flow** end to end: submit, poll, apply, file deletion.

Evaluation note: evaluation answers have no live chat, so threads and the standalone query do not apply to
them; the relevance floor does (it is part of retrieval), and memory builds now verify in batches. Results
recorded before this change (docs/RESULTS.md) predate both.

### Tests (offline)

`tests/test_threads.py` (short chats, a new topic leaves the old one out of the prompt, going back, follow-up
wording, the standalone query, the answer's label moving a message forward or back and removing a thread made
for one message, `open_thread`, chats from before threads, forgetting, threads off, the relevance floor),
`tests/test_deep_batching.py` (12 notes in two calls, shared turns sent once, a missing verdict, one note per
call, pages in batches that cannot cite another entity's notes), `tests/test_batch_api.py` (offline batch end
to end, one batch at a time and metered results, a note changed meanwhile, a failed batch, the direct path,
forgetting, and the OpenAI request and result formats against a fake client), and browser tests for the topic
divider and the waiting batch on the Dreaming page.

## 10. Compaction per topic and storylines

Status: **built.** Runs offline in the tests; not measured on a paid run. It completes the design in
[docs/CONTEXT-THREADS.md](docs/CONTEXT-THREADS.md) (sections 4.4 and 4.6).

### Compaction per topic thread

Before, a chat with several topic threads sent the current thread's most recent turns that fit the history
budget, and dropped the older ones from the prompt (they stayed reachable through `open_thread` and retrieval).
Now each thread is compacted on its own, as a whole session is: once a thread passes the budget, its older
turns become a cited running summary of that thread only.

| | Before | Now |
|---|---|---|
| Session block, several threads | one line per other topic, then the current thread's recent turns | one line per other topic, then **this topic's summary**, then its recent turns |
| A summary covers | the whole session | one thread (a chat with one thread: the whole session, as before) |
| Going back to a topic | its recent turns only | its own summary and recent turns |
| `/compact` in a split chat | the whole session | the current thread (the thread of the latest turn) |

- **Data model (schema v10):** `session_compactions` gains a `thread` column (0 = the session as a whole),
  added on open. Thread 1 also reads the rows from before the split or before v10: until a chat splits, all
  of it is thread 1, so a summary made then is thread 1's. Versions still count per session.
- **What you see:** a reopened chat draws one compaction divider per topic ("Topic T1 compacted · 6 earlier
  turns summarised"); the context meter says which topic it measures. The API adds `thread` to the context
  and compaction states, and `compactions` (the latest summary of each thread) to a session.
- **Cost:** one compact call when a thread passes the budget, as for a session. No call in short chats.

### Episodes and storylines (thread-aware dreaming)

A chat about a trip in March and another in May were two unrelated sessions to dreaming: the entity's wiki page
listed their notes by date with nothing to say they were one story. Now:

1. **Light pass, no extra call.** The extract call sees a split chat's turns grouped by topic ("Topic T1 (Goa
   beach trip): …"), and its output gained `episodes`: a 3 to 8 word title per topic. Each (session, thread)
   becomes an **episode**: the title, the session date, its turns, and through them its notes. A chat that
   never split is one episode. A reply without titles still records the episodes (the thread's title, or the
   first words of its first message).
2. **Deep pass, no model call.** A new step before pages, **Link episodes into storylines**, embeds each new
   or changed episode (its title and its notes) in one batched request and compares it with each
   **storyline**'s centroid (a running sum, like a thread's). It joins the closest one at a cosine similarity
   of 0.55 or more (`AGENT_MEMORY_STORYLINE_LINK_ABOVE`), or 0.40 when they share an entity other than the user
   (`AGENT_MEMORY_STORYLINE_SHARED_ENTITY`); otherwise it starts a storyline, named after its first episode.
   An episode with no notes (small talk) joins nothing. Without a real embedder, the hashed bag-of-words one
   stands in and both bars are halved (it scores related texts about 0.25 where a real embedder gives about
   0.6).
3. **Pages.** The page prompt lists the entity's episodes by storyline (`S1 Goa beach trip (2 episodes)`, then
   each episode's date, title and the note ids it holds), and the instructions say to tell the history storyline
   by storyline. A page is rebuilt when its notes change or when their episodes are linked anew. A storyline
   with one episode adds nothing to the prompt.

- **Data model (schema v11):** `episodes` (E1, E2…: user, session, thread, title, date, turn ids, storyline,
  vector) and `storylines` (S1, S2…: title, centroid sum and count, entities). Notes are not copied: an
  episode's notes are the active notes citing its turns.
- **Forgetting** a session deletes its episodes and dissolves every storyline they were in (its title and
  centroid came from them too); the other episodes are linked again on the next deep pass. Forgetting a user
  removes all of them.
- **What you see:** Memory → **Storylines** lists each storyline with its episodes (date, title, chat and
  topic, note chips) and the episodes not in one. The Dreaming page's Pages stage shows how each episode was
  linked (joined, new, kept). API: `GET /v1/users/{user_id}/storylines`. `dream --plan` reports
  `episodes_to_link`.
- **Cost:** no model call added; a few output tokens per extract call for the titles, and one embedding
  request per deep pass that has episodes to link.
- **Off switch:** `AGENT_MEMORY_STORYLINES=0` stops linking (episodes are still recorded).

### Decisions and alternatives rejected

| Decision | Alternative rejected | Why |
|---|---|---|
| Episode titles from the extract call | A separate call to segment or title episodes | The extract call already reads every turn; a title costs a few output tokens |
| Link by embeddings, with a lower bar for a shared entity | A model call to judge each pair, or entity overlap alone | Linking runs on every deep pass; an entity such as a city spans unrelated trips, so it only lowers the bar |
| A storyline is named after its first episode | A model-written storyline title | No call; the page writer sees every episode title and can name the story in prose |
| Forgetting dissolves storylines and relinks the rest | Subtracting the forgotten episode from the centroid | The title and the sums came from the forgotten chat; relinking is cheap and leaves no trace of it |
| Summaries per thread in the same table | A table per thread summary | One column; old rows keep working as thread 1's |

### Risks to watch on the first real run

- **Storyline thresholds** were set without data. On the Memory page, two different topics in one storyline
  mean raising `AGENT_MEMORY_STORYLINE_LINK_ABOVE`; the same topic split in two means lowering it, or the
  shared-entity bar.
- **Episode titles** should name the topic, not the mood of the chat; check a few on the Storylines tab.
- **Pages** should tell a storyline in order without dropping notes outside it; compare a page of an entity
  with two storylines before and after.

Evaluation note: evaluation answers have no live chat, so compaction per thread does not apply to them; memory
builds do record an episode per session and link storylines, so wiki pages built now differ from those behind
the results recorded so far (docs/RESULTS.md).

### Tests (offline)

`tests/test_threads.py` (each thread compacted on its own, going back reads that topic's summary, an old
summary belongs to thread 1, the v10 column added to an old database, the API compacting and reporting the
current thread), `tests/test_storylines.py` (an episode per session titled in the same call, a reply without
titles, a split chat grouped by topic with an episode per thread, a continued session extending its episode,
two trip chats in one storyline and a Python chat in another, no model call and no relinking, a strict bar, the
off switch, small talk, the page prompt by storyline, a page rebuilt when its episodes are linked, forgetting,
the API), and browser tests for per-topic compaction dividers and the Storylines tab.
