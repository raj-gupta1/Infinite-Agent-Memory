# Topic threads: keeping unrelated turns out of the answer

Status: **built** (all three steps of section 8), offline-tested, not yet run against a paid API. How it
was built and where it differs from this design: [DESIGN.md section 9](../DESIGN.md#topic-threads) and
[section 10](../DESIGN.md#10-compaction-per-topic-and-storylines). In short: schema v9 with a `thread_turns`
mapping table instead of a `turns.thread_id` column (transcripts stay append-only); the message is embedded on
its own for routing (one embedding request, only once a chat is long); compaction runs per thread (schema v10);
episodes and storylines are tables of their own (schema v11), and episodes are titled by the extract call.

## 1. The problem

A chat session mixes topics. You ask about a trip, then about a Python error,
then go back to the trip. Today every recent turn of the session goes into the
prompt word for word, whatever its topic:

- [answerer.py:74-77](../src/agent_memory/agent/answerer.py#L74-L77) sends
  the session window (up to `AGENT_MEMORY_HISTORY_BUDGET`, 6,000 tokens by
  default). Compaction ([compaction.py](../src/agent_memory/agent/compaction.py))
  starts only when the session is too *long*; it never looks at the *topic*.
- [answerer.py:80](../src/agent_memory/agent/answerer.py#L80) searches memory
  with the raw message. A follow-up like "what about her sister?" is searched
  as exactly that, with nothing to say who "her" is.

So the system has two faults that point in opposite directions:

| Fault | Example | Effect |
|---|---|---|
| Too much context | Trip turns are in the prompt while you ask about Python | The model can be pulled off course by text that has nothing to do with the question |
| Too little context | "What about her sister?" | Retrieval misses, because the search query lacks the antecedent |

Both are well documented. Irrelevant text in the prompt lowers accuracy
(Shi et al. 2023, *LLMs can be easily distracted by irrelevant context*), and
models lose accuracy over long multi-turn chats, partly because early turns
keep steering later answers (Laban et al. 2025, *LLMs Get Lost in Multi-Turn
Conversation*).

## 2. Why this is a memory problem

Long-term memory should keep everything. **Working memory** — what is in the
prompt right now — should hold only the thread being worked on. People do the
same: experience is chunked into events at topic changes, and what is "in
mind" resets at those boundaries while the past stays retrievable.

The system already has two memory timescales. This design adds the third:

| Timescale | Job | Today |
|---|---|---|
| Every message | Which topic is this? What context does it need? | **missing** (this design) |
| Within a session | Keep a long session within budget | compaction (by length) |
| Between sessions | Consolidate, verify, link, forget | dreaming (light + deep pass) |

Dreaming stays the foundation for long-term memory, but it runs after the
exchange, so it cannot stop a topic leaking into the *current* answer.

## 3. Research this draws on

| Work | Idea we take |
|---|---|
| SeCom (Pan et al., ICLR 2025) | Store and retrieve memory as **topic segments**, not whole sessions or single turns; segments cut noise |
| EM-LLM (Fountas et al., ICLR 2025) | Event boundaries where the next message is "surprising" given the current one |
| Nemori (2025) | Event-segmentation theory for episodic memory: one episode per coherent event |
| LightMem (2025) | Filter irrelevant input early; topic-grouped short-term memory; long-term update offline ("sleep") |
| Membox (Jan 2026) | Same-topic messages grouped into "boxes", linked when the topic comes back later |
| Conversational query rewriting (TREC CAsT line of work) | Rewrite a follow-up into a standalone query before searching |
| Sleep-time compute (Lin et al., 2025) | Heavy memory work offline — our dreaming |

## 4. The design

### 4.1 Threads

Every turn gets a `thread_id`. A thread is a run of turns about one topic
inside a session; a session can have several, and a thread can be resumed.
Schema change: `turns.thread_id` plus a small `threads` table
(`id, session_id, title, centroid vector, first_idx, last_idx`) — schema v8. *(Built as schema v9:
`threads` keeps the centroid as a running sum, and a `thread_turns` table maps user turns to threads.)*

### 4.2 Routing each message (no LLM call)

For each new user message, decide one of: **continue** the active thread,
**start** a new one, or **return** to an earlier one. This runs on every
message, so it must cost nothing:

0. **Off in short chats.** Threads switch on once the session passes ~2,000
   tokens. Below that, everything fits and old turns barely distract.
1. **Embedding check.** We already embed the message for retrieval. Compare
   it with each thread's centroid (mean of its turn vectors).
   - Clearly similar to the active thread → continue.
   - Clearly similar to an earlier thread and not the active one → return.
   - Clearly unlike all of them → new thread.
   - Unsure → continue (today's behaviour).
2. **Cue words.** "As I said before", "back to…", or a pronoun with no
   antecedent in the message push towards continue/return.
3. **Free correction from the answer call.** The answer's structured output
   gets a `topic` field (`same` / `new` / `return:<thread>`, plus a short
   title). It costs a few output tokens, names new threads, and corrects a
   wrong embedding decision from the next message on.

An earlier draft added a small LLM call for unsure cases; it was dropped for
cost (see [LLM-CALLS.md](LLM-CALLS.md), section 5).

**Bias towards continue.** A wrong split loses context the answer needs; a
wrong merge only adds some noise — which is today's behaviour. The thresholds
are set so that "unsure" means "continue".

### 4.3 Building the prompt

| Block | Today | With threads |
|---|---|---|
| Session window | last ≤6,000 tokens of the session, any topic | the **active thread's** turns, word for word |
| Other threads | mixed into the window | one line each: `earlier in this chat: [t2] Goa trip planning, 6 turns` |
| Compaction summary | one summary of the whole early session | one summary per thread (compaction runs per thread) |

A new `open_thread(thread_id)` tool lets the model pull an earlier thread back
in when the one-line stub is not enough. That tool is the safety net for a
wrong split. Every thread's turns stay citable, so provenance is unchanged.

Prompt caching: the active thread grows like today's window. Switching thread
changes the session block, so the cache prefix breaks at a switch — the
instructions and injected-context blocks before it are unaffected.

### 4.4 Searching with a standalone query

Retrieval searches with a query that stands on its own: the message plus the
previous user turn of the active thread. That is enough for most "what about
her?" follow-ups, BM25 and vectors both benefit, and it needs no LLM call. If
the first evidence still misses, the answer model's one `memory_search` round
can search with its own, fully resolved query.

The raw message is still what the answer model sees; only the search query
changes.

### 4.5 Relevance floor: "no memory" is a valid result

Retrieved notes can be as distracting as old turns. A minimum fused score
(after RRF) lets retrieval return nothing for small talk, instead of always
filling the evidence block with the top-k.

### 4.6 Dreaming with threads

- **Light pass:** extract per thread, so each thread becomes one **episode**
  (the SeCom/Nemori unit) with a title, its notes and its source turns.
- **Deep pass:** link episodes on the same topic across sessions (Membox's
  "topic continuity"), so "the trip" in March and "the trip" in May become one
  storyline on the entity's wiki page.

*(Built: the extract call sees a split chat's turns grouped by thread and returns
a title per thread in the same call; the deep pass links episodes by embedding
similarity, with a lower bar when they share an entity, and no model call. See
[DESIGN.md section 10](../DESIGN.md#episodes-and-storylines-thread-aware-dreaming).)*

## 5. What it costs

- **LLM calls:** none added, in any case. Routing reuses the retrieval
  embedding; the topic label rides on the answer call.
- **Latency:** milliseconds.
- **Tokens:** a few more output tokens for the `topic` field; fewer input
  tokens per answer in long, mixed chats, since off-topic turns leave the
  prompt.

See [LLM-CALLS.md](LLM-CALLS.md) for the full call budget per message.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Wrong split hides needed context | Bias to continue; stubs show every thread; `open_thread` tool |
| Rapid back-and-forth between two topics | Threads can be resumed; centroids make "return" cheap |
| Thresholds tuned on too little data | Start conservative; log every routing decision in the trace so it can be reviewed in "How it works" |
| More moving parts to explain | One new trace step ("Thread routing") showing the scores and the decision |

## 7. How we would check it (not run; needs your OK on spend)

Free first: the offline backend ([llm/offline.py](../src/agent_memory/llm/offline.py))
lets unit tests cover routing, prompt assembly and `open_thread` without any
API call.

If a paid check is wanted later, a small suite would show the effect:

- **Distraction set:** LongMemEval questions with unrelated question–answer
  turns (including similar names) inserted before the question in the same
  session.
- **Follow-up set:** questions that only make sense with the previous turn.
- Compare threads on/off: accuracy, prompt tokens, and whether the cited
  evidence was the right evidence.

## 8. Build order

1. Schema v8 (`thread_id`, `threads`), routing by embeddings, the answer's
   `topic` field, prompt assembly with stubs, `open_thread` tool, trace step,
   offline tests. **Done** (schema v9).
2. Standalone search query; relevance floor. **Done.**
3. Thread-aware dreaming (episodes, cross-session links), and compaction per
   thread. **Done** (schemas v10 and v11).

Threads come last in the overall order in [LLM-CALLS.md](LLM-CALLS.md)
section 6, after the cheaper cost changes.

This is an architecture change (new per-message step, schema change, new
prompt layout); it has entries in ARCHITECTURE.md's "Architecture changes
since the first build".

## 9. A note on benchmarks

LoCoMo and LongMemEval quiz a system on a chat log it has read. They do not
test what to keep in working memory, how facts change over many sessions, or
whether old context distracts the answer — the problem this design is about.
LoCoMo conversations and LongMemEval-S histories also fit in a modern context
window, so full-context baselines are hard to beat (our first 5-question run:
ours 80%, full-context 80%). Plan: LongMemEval stays the public comparison,
LoCoMo a quick check, and the suites in section 7 test what this system does
differently.
