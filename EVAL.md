# EVAL: does this memory work, and what does it cost?

The evaluation answers three questions on public benchmarks with gold evidence:

1. **Accuracy.** Does this memory answer questions about long chat histories better than simpler designs and
   than another memory system, with the same model?
2. **Provenance.** Do its citations point at the turns that actually hold the answer?
3. **Cost.** How many tokens and how much time does it take per question, and to build the memory?

**Status:** the pipeline is built and tested offline (stub model and judge), on both benchmarks. No result with
a real model exists yet: a run needs an API key and costs money (see [Cost](#cost)). When a run finishes, its
report goes in [Results](#results).

## Why not just quote published numbers?

Published memory benchmarks mostly come from the vendors themselves, and they disagree:
- the same system scores differently from one paper to the next;
- the judge used for LoCoMo has been shown to accept many deliberately wrong answers;
- including or excluding LoCoMo's adversarial category moves scores by ten points or more.

So the comparison here is run, not quoted. Every system answers the same questions with the same model and is
graded by the same judge. Mem0, an open-source memory system, runs inside this harness as one of the systems.

## Benchmarks

| | LongMemEval | LoCoMo |
|---|---|---|
| Source | [Wu et al., ICLR 2025](https://github.com/xiaowu0162/LongMemEval), cleaned release | [Maharana et al., ACL 2024](https://github.com/snap-research/locomo) |
| Licence | MIT | CC BY-NC 4.0 (non-commercial research and evaluation) |
| Data | 500 questions, each with its own haystack of about 48 chat sessions (about 123k tokens) | 10 two-person conversations (19 to 32 sessions, about 21k tokens each), 1,986 questions |
| Memory built | once per question | once per conversation, shared by its questions |
| Question types | single-session user, assistant and preference; temporal reasoning; knowledge update; multi-session; 30 abstention questions (`_abs`) | single-hop, multi-hop, temporal, open-domain; 446 adversarial questions (never said) |
| Gold evidence | turns marked `has_answer`, sessions in `answer_session_ids` | dialogue ids per question (mapped to turn ids) |
| Pinned to | dataset revision `98d7416c`, SHA-256 published by Hugging Face | repository commit `cbfbc1db`, SHA-256 `79fa87e9…` (computed on download, matches an independent record) |

Files download into `data/` (git-ignored) on first use and are checked against their hash on every run.

**Samples.** Questions are drawn with a fixed seed, stratified by type, with abstention/adversarial as its own
stratum, in proportion to the full set:
- LongMemEval: 60 questions.
- LoCoMo: 200 questions, covering all 10 conversations.

Set `n = 0` to run everything.

**How LoCoMo is converted.** Both speakers' turns are ingested as user turns prefixed with the speaker's name,
for example `Caroline: …`, and image captions are kept as text. The question date is the last session's
date.

## Systems

Every system answers with the same model (`gpt-5.5` by default), so differences come from memory, not from the
model.

| System | What the model sees | Stands for |
|---|---|---|
| `no-memory` | the question and the date | lower bound |
| `full-context` | every session, oldest first, up to 120k tokens (oldest dropped beyond that) | replaying everything |
| `rag-turns` | the 20 turns closest to the question by `text-embedding-3-small` similarity | plain vector RAG, the original Miro diagram's retrieval |
| `ours` | this system: injected context, hybrid retrieval (BM25 + vectors + graph) over notes, pages and turns, tools, skills, provenance checks | the merged design |
| `mem0` | Mem0's retrieved memories, answered with the prompt Mem0 publishes for LoCoMo | another memory system, open source |

**Mem0 in this harness** (`eval/mem0_system.py`, optional: `uv sync --extra compare`):
- **Building its memory.** Mem0 2.x builds memory its own way: its model extracts facts from each session and
  updates a local Qdrant store, one store per memory.
- **Answering.** It searches 30 memories per question. It answers with Mem0's published answer prompt (copied
  unchanged, Apache-2.0, `eval/third_party/`), using the same model as every other system.
- **Dates.** The open-source `Memory.add` refuses timestamps; they are a feature of Mem0's hosted platform.
  Each session's date is therefore given in its first message and stored as metadata, and every retrieved
  memory is shown to the answering model with its session date.
- **Token counts.** Mem0's own model calls, for extraction and updates, are not counted in the token totals;
  only its answer calls are.
- **Backends.** With OpenAI it uses `text-embedding-3-small` and flags `gpt-5.5` as a reasoning model, so no
  temperature is sent. With Claude and no OpenAI key, it uses a local fastembed embedder.

**Ablations** (`evals/ablations.toml`), each with one part switched off:

| System | Switched off | Tests |
|---|---|---|
| `ours-no-dreaming` | the whole Dreaming agent: retrieval over raw turns only | what dreaming adds |
| `ours-no-graph` | graph retrieval | multi-hop and entity questions |
| `ours-bm25` | vectors (keyword search only) | paraphrased questions |
| `ours-no-skills` | built-in and learned skills | time reasoning and abstention |
| `ours-no-verify` | the grounding check | how many correct answers the check removes, and how many wrong ones |

**Not built yet:**
- a periodic-summary baseline (the Miro diagram's consolidation);
- ablations for the injected context alone, tool search, and the fixed vs adaptive schedule;
- other memory systems, such as Letta and Zep's Graphiti;
- an export to Inspect AI.

**How memory is built.** The history is ingested, then dreamed once: a light pass over every session, oldest
first, then one deep pass. In real use, dreaming runs after each session; ingesting the history first changes
when dreaming happens, not what it sees. Builds are cached on disk and shared by every run on the same data and
model, so the ablations reuse the main run's builds.

## Grading

**LongMemEval.** The benchmark's official judge prompts, copied verbatim from its evaluation script, with one
template per question type plus the abstention template. Its official parse also applies: an answer is correct
when `yes` appears in the judge's reply. Deviations:
- **Judge model.** `gpt-5.5` at low effort, not `gpt-4o-2024-08-06` at temperature 0. Scores compare fairly
  between the systems here, but not directly with published LongMemEval numbers.
- **Reply format.** The judge's yes/no reply arrives inside a JSON field and is parsed as the official script
  does.

**LoCoMo**, scored the way Mem0 and Zep report it, plus a stricter score:
- **Headline: Mem0's judge.** Mem0's binary judge prompt (`mem0ai/memory-benchmarks`, commit `4b61c5d`,
  Apache-2.0, copied unchanged) on categories 1 to 4. That judge is lenient: partial lists, dates within 14 days
  and durations within 50% all count as correct.
- **Token F1.** LoCoMo's own metric, normalised token overlap with the gold answer, without its stemming step.
  It is deterministic and stricter.
- **Adversarial questions (category 5)** have no gold answer. They are graded with LongMemEval's abstention
  prompt (correct when the response says the conversation never mentions it) and reported separately, never
  mixed into the headline.

Every run writes these notes into its manifest and report.

## Metrics

| Metric | Definition |
|---|---|
| Accuracy | Share of questions the judge marks correct: overall, answerable (LoCoMo: categories 1 to 4), and per type |
| F1 | Mean token F1 (LoCoMo) |
| Abstention accuracy | Accuracy on questions whose right answer is "never mentioned" |
| Citation precision and recall | Cited sessions and turns against the gold evidence (answerable questions; systems that cite) |
| Evidence reaching the model | Share of the evidence sessions that appear anywhere in what the model was shown |
| Latency | Wall-clock per answer, p50 and p95, including retrieval |
| Tokens and cost | Uncached input, cached input and output tokens per question; cost if `pricing` is set |
| Memory build | Per memory: time, model calls, tokens and cost to ingest and dream |
| Significance | Against `ours`: paired bootstrap 95% interval of the accuracy difference (10,000 resamples) and an exact McNemar test |

With 60 to 200 questions, only large differences will be significant. Read the per-type numbers as directions,
not findings.

## Running it

### Testing on your machine, step by step

Everything runs locally: the CLI does the work, the server on `localhost` shows it.

1. **Key.** Put `OPENAI_API_KEY=...` in `.env` in the project folder (the folder with `evals/` and
   `pyproject.toml`). Check it without printing it: `uv run agent-memory eval plan --config evals/locomo-quick.toml`
   says `cannot run` if it is missing.
2. **Console.** From the project folder, `uv run agent-memory serve`, then open
   <http://127.0.0.1:8000/ui/#/eval> in the **You** profile. Start the server from the project folder: `.env`,
   `evals/` and `runs/` are read from the folder it starts in (it warns in its terminal if they are not there).
3. **A free dry run first** (offline stub model, no key, about a minute):
   `uv run agent-memory --llm offline eval run --config evals/smoke-locomo.toml`.
4. **A few real questions.** Pick one of these (each asks before spending; `--yes` skips the question):

   ```bash
   uv run agent-memory eval plan --config evals/locomo-quick.toml          # size, token estimate, run name: no model calls
   uv run agent-memory eval run  --config locomo-5                         # 5 questions, one per type, 1 conversation
   uv run agent-memory eval run  --config evals/locomo-quick.toml          # 10 questions from 2 conversations, 4 systems
   uv run agent-memory eval run  --config evals/locomo.toml --n 20         # 20 questions, saved as runs/locomo-n20
   uv run agent-memory eval run  --config evals/locomo.toml --types temporal --n 5     # only one question type
   uv run agent-memory eval run  --config evals/locomo.toml --conversations conv-26 --n 10  # only conversations already built
   uv run agent-memory eval run  --config evals/locomo.toml --questions conv-26-q53,conv-42-q252 --systems ours
                                                                            # exact questions, e.g. to recheck a fix
   ```

5. **Watch it.** The console's Evaluation page shows the run live (answered, failed, graded and accuracy so far
   per system, plus its logs). In a terminal: `tail -F runs/<name>/run.log` or `tail -F runs/<name>/app.log`.
6. **Read the result.** `runs/<name>/report.md`, or the Evaluation page. Then save it:
   `git add runs/<name> && git commit -m "Eval: <name> results"`.

**Partial runs.** `--n`, `--types`, `--questions` and `--conversations` (and the console's **questions** box) run
fewer questions than the config. How many to run, and when: [README](README.md#evaluating-how-many-questions-and-when). A partial run is saved under its own name (`locomo-n20`, `locomo-temporal-n5`, `locomo-q1a2b3c`;
`--name` sets one), because a run folder keeps one sample. `--n` samples by question type, so it needs at least
one question per type (5 for LoCoMo); `--questions` takes any ids. Memory builds are shared by every run on the
same data and model, so a partial run's builds are reused by the full run later, and questions on conversations
that are already built cost only the answers.

### Where the time goes

Measured on the first real run (`runs/openai-check`, gpt-5.5):

| Part | Time | Why |
|---|---|---|
| Memory build, once per conversation | 12 to 19 minutes | Dreaming reads every session (19 to 30 per LoCoMo conversation) in order, because later sessions update earlier notes: 81 to 141 model calls, 240k to 480k input tokens per conversation. Builds run in parallel (`concurrency = 4`) and are cached in `runs/_memory/`. |
| One answer, baselines | about 3 to 5 s | One model call. A gpt-5.5 call with reasoning takes a few seconds even for a short prompt (no-memory: 135 input tokens, 3.1 s). |
| One answer, ours | about 5 to 19 s (measured before the leaner answer) | Then: two to four model calls one after another: the answer, one more call per tool round (loading a skill such as `reasoning-about-time`, or `memory_search`), then the grounding check that reads every cited turn (2 to 10 s). Now: built-in skills are in the prompt (no loading round), at most one extra tool round, and the grounding check runs on the small model, so expect one or two calls on the main model plus a small one. Retrieval itself takes under a second. |
| Grading | seconds | One short judge call per answer, in parallel. |

So a first run on new conversations is dominated by memory builds; once they are built, re-running questions takes
seconds per question (the two-question recheck below took under a minute). Both ways to cut the answer time named
here before are now built (DESIGN.md section 8): the short built-in skills sit in the prompt instead of a
load_skill round, and the grounding check runs on a smaller model. Memory builds also verify ten notes per call
now (DESIGN.md section 9), so a build makes fewer calls than the figures above. Evaluation answers have no live
chat, so topic threads do not apply to them, but the vector relevance floor does. Memory builds also record
an episode per session and link episodes into storylines, which wiki pages now follow (DESIGN.md section 10; no
model call added). Results recorded before these changes used the old path, so compare like with like.

**From the console.** Open **Evaluation**. Your profile lists the real runs; the **Demo · Kalki** profile lists the
free practice runs on the offline stub model.
1. Pick a config and click **Plan and estimate** to see the sizes and the input-token estimate. The first plan
   downloads the dataset.
2. Click **Run**. A run with a real model asks for confirmation first, and it is refused up front if a key or
   the Mem0 package is missing.
3. The run goes in the background and shows its progress lines. Its results appear on the same page when it
   finishes.

**From the command line:**

```bash
uv sync --extra compare                                   # only for the mem0 system
uv run agent-memory eval plan --config evals/locomo.toml  # sizes and a token estimate; downloads the data; no model calls
uv run agent-memory eval run  --config evals/locomo.toml  # LoCoMo: no-memory, full-context, rag-turns, ours, mem0
uv run agent-memory eval run                              # LongMemEval: no-memory, full-context, rag-turns, ours
uv run agent-memory eval run  --config evals/ablations.toml
uv run agent-memory eval report runs/locomo-200           # rebuild results.json and report.md from the raw files
uv run agent-memory --llm offline eval run --config evals/smoke-locomo.toml   # free: the whole LoCoMo path, offline
uv run agent-memory --llm offline eval run --config evals/smoke.toml          # free: the whole LongMemEval path
```

Configs live in `evals/*.toml`; `--config` takes a path or just the name (`--config locomo-5`). A config that
does not exist is an error, not a fall-back to the defaults. The command-line flags `--name`, `--dataset`, `--n`, `--types`, `--questions`,
`--conversations` and `--systems` override them. A run with a real model asks before spending (`--yes` skips the question), and refuses to start when a
key or package is missing.

**Outputs**, under `runs/`. Run folders are committed to git so every result is kept with the code that
produced it (the manifest records that commit). In `runs/_memory/` only the build summaries (`.json`) are
committed; the memory databases (`.db`) are git-ignored, so each machine builds its own:

```
runs/<name>/
  manifest.json           config, dataset file + SHA-256 + revision, question ids, git commit, method notes
  run.log                 timestamped progress: start/resume, each failed answer or grade, the final scores and
                          where they were saved (appended on every resume)
  app.log                 every log line the run produced: memory builds (start, time, tokens), dreaming, progress
  .running                while the run is going: its process id (removed when it ends; the console's live view reads it)
  raw/<system>.jsonl      one answer per question: text, citations, evidence shown, tokens, latency
  grades/<system>.jsonl   the judge's reply, verdict and F1 per answer
  results.json            every metric (shown on the console's Evaluation page)
  report.md               the tables
runs/_memory/<dataset>-<backend>-<model>/<build>/<memory>.db   memory builds, shared between runs (mem0/ holds Mem0's stores;
                                                                databases git-ignored: large, rebuilt from the data; a
                                                                summary without its database counts as not built)
```

Every answer and grade is written the moment it finishes, so a crash or a stopped server loses at most the
calls in flight. The same lines also go to `logs/agent-memory.log`.

**Watching a run live.** The console's Evaluation page shows a run in progress, whether it was started there or
on the command line: answered, failed and graded counts per system, accuracy so far (grading starts once every
question is answered), and the run log and all logs, refreshed every few seconds; when the run finishes it
switches to the full results, whose saved logs stay one click away. In a terminal:

```bash
tail -F runs/<name>/run.log     # progress and each failure
tail -F runs/<name>/app.log     # everything the run logs
```

Runs are resumable (answered questions are skipped, failed ones retried) and rebuildable (`eval report` needs no
model calls). A run directory refuses a different sample or model. The raw and grade files are append-only, so a
resumed run keeps the failed attempts beside the retries. Error text is checked for API-key-like strings
(`sk-...`, even masked ones a provider echoes back) and redacted before it is written.

To save a run in git once it finishes:

```bash
git add runs/<name> && git commit -m "Eval: <name> results"
```

## Cost

`eval plan` estimates input tokens before anything is spent. Output and reasoning tokens come on top, and
prompt caching lowers the real cost.

| Run | Estimated input tokens | Biggest parts |
|---|---|---|
| LoCoMo quick check, 10 questions, 4 systems (`evals/locomo-quick.toml`) | about 1.0M | memory builds 0.6M (2 conversations), `full-context` 0.2M |
| LoCoMo, 50 questions, 4 systems (`--n 50`) | about 5.4M | memory builds 3.4M (all 10 conversations), `full-context` 1.1M |
| LoCoMo, 200 questions, 5 systems (`evals/locomo.toml`) | about 12.8M | `full-context` 4.5M, memory builds 3.4M, `ours` 2.4M, Mem0 1.3M |
| LongMemEval, 60 questions, 4 systems (`evals/longmemeval.toml`) | about 126M | memory builds 118M (one 115k-token history per question), `full-context` 7.2M |
| LongMemEval ablations, after the main run | about 4.5M | builds are reused |

Memory builds are estimated at 16 input tokens per token of history, measured on the first `gpt-5.5` LoCoMo builds
(12x to 20x; they also write 63k to 94k output tokens per conversation). Builds are paid once per machine and
data/model: later runs, of any size, reuse them.

LoCoMo is the cheaper way to start: it has only 10 memories to build, and it is the benchmark Mem0 and Zep
report on. LongMemEval needs cheaper builds, or a small `--n`, before a full run makes sense. To report dollars, add the provider's prices to a config under `[pricing."gpt-5.5"]` (`input`,
`cached_input`, `output`, per million tokens).

## Results

Every run folder is committed under `runs/`. What the results mean, question by question:
[docs/RESULTS.md](docs/RESULTS.md). So far:

| Run | Questions | Result | What it shows |
|---|---|---|---|
| `runs/openai-check` | 5 LoCoMo | no-memory 20%, full-context 80%, rag-turns 80%, ours 40% | The pipeline works end to end with gpt-5.5. Too few questions to compare systems (McNemar p = 0.5). Both of ours' misses were the grounding check removing a correct segment: a date resolved from "this week" (the check was not shown turn dates) and "I don't have a record of …" for a false premise (an absence cannot be cited). |
| `runs/fix-check-grounding` | the 2 missed questions, ours only | 2 of 2 | After the fix: the check sees when each cited turn was said, and `not_found` segments say what memory does not show. |
| `runs/openai-check-ours-after-fix` | the same 5, ours only | ours 80% | Ours now ties full-context and rag-turns on these 5 (the baselines do not use the changed code). Still too few to rank systems. |

The offline smoke runs (`runs/smoke`, `runs/smoke-locomo`) exercise every step with a rule-based stub; their
numbers say nothing about memory quality.

## Code

| File | Does |
|---|---|
| `eval/dataset.py` | pinned downloads with hash checks, LongMemEval and LoCoMo loading, stratified sampling |
| `eval/systems.py` | the systems and ablations; memory builds per memory key; token accounting |
| `eval/mem0_system.py` | Mem0 as a system under test |
| `eval/grader.py` | LongMemEval's official judge; LoCoMo with Mem0's judge and token F1 |
| `eval/third_party/` | Mem0's LoCoMo prompts, copied unchanged, with their Apache-2.0 licence |
| `eval/metrics.py`, `eval/stats.py` | metrics, paired bootstrap and McNemar |
| `eval/run.py` | plan, up-front checks, answer and grade (parallel, resumable) |
| `eval/report.py` | `results.json` and `report.md` from the raw files |
| `api/routes/evaluation.py` | configs, plan, start a run, results (used by the console) |
| `tests/test_eval.py` | offline end-to-end runs on small datasets in both official formats, with a stand-in Mem0 |
