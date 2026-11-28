# EVAL: does this memory work, and what does it cost?

The evaluation answers three questions on a public benchmark with gold evidence:

1. **Accuracy.** Does this memory answer questions about long chat histories better than simpler designs
   using the same model?
2. **Provenance.** Do its citations point at the turns that actually hold the answer?
3. **Cost.** How many tokens and how much time does it take per question, and per user to build the memory?

**Status:** the pipeline is built and tested offline (stub model and judge). No result with the real model
exists yet, because a run needs `OPENAI_API_KEY` and costs money (see [Cost](#cost)). When a run finishes,
its report goes in [Results](#results).

## Benchmark

[LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025), cleaned release, MIT licence.
Each of its 500 questions comes with a haystack: a user's past chat sessions, with dates, in which a few turns
hold the answer. The benchmark marks those turns (`has_answer`) and their sessions (`answer_session_ids`), so
citations can be scored against gold evidence.

| File | Haystack per question | Use |
|---|---|---|
| `longmemeval_oracle.json` | only the evidence sessions | smoke tests, retrieval-free upper bound |
| `longmemeval_s_cleaned.json` | about 48 sessions, about 123k tokens | **the main run** |
| `longmemeval_m_cleaned.json` | about 500 sessions | scale tests (not planned) |

Files are pinned to dataset revision `98d7416c24c778c2fee6e6f3006e7a073259d48f` and checked against the SHA-256
Hugging Face publishes for each, so every run reads exactly the same data. They download into `data/`
(git-ignored) on first use.

**Question types:** single-session-user, single-session-assistant, single-session-preference,
temporal-reasoning, knowledge-update and multi-session. 30 questions are **abstention** questions (their id
ends in `_abs`): the haystack doesn't hold the answer, and the right reply says so.

**Sample.** 60 questions, drawn with a fixed seed and stratified by type, with abstention as its own stratum,
in proportion to the full set. From `longmemeval_s` with seed 7 that is: temporal-reasoning 15, multi-session
14, knowledge-update 9, single-session-user 8, single-session-assistant 7, abstention 4,
single-session-preference 3. Set `n = 0` to run all 500.

## Systems

Every system answers with the same model (`gpt-5.5`), so differences come from memory, not from the model.

| System | What the model sees | Stands for |
|---|---|---|
| `no-memory` | the question and the date | lower bound |
| `full-context` | every session, oldest first, up to 120k tokens (oldest dropped beyond that) | replaying everything |
| `rag-turns` | the 20 turns closest to the question by `text-embedding-3-small` similarity | vector RAG, the original Miro diagram's retrieval |
| `ours` | this system: injected context, hybrid retrieval (BM25 + vectors + graph) over notes, pages and turns, tools, skills, provenance checks | the merged design |

**Ablations** (`evals/ablations.toml`), each one switch off:

| System | Switched off | Tests |
|---|---|---|
| `ours-no-dreaming` | the whole Dreaming agent: retrieval over raw turns only, no notes, graph, pages, injected context or learned skills | what dreaming adds |
| `ours-no-graph` | graph retrieval | multi-hop and entity questions |
| `ours-bm25` | vectors (keyword search only) | paraphrased questions |
| `ours-no-skills` | built-in and learned skills | time reasoning and abstention |
| `ours-no-verify` | the grounding check | how many correct answers the check removes, and how many wrong ones |

Not built yet: a periodic-summary baseline (the Miro diagram's consolidation), and ablations for the injected
context alone, tool search, and the fixed vs adaptive schedule.

**How memory is built for a question.** The haystack is ingested as that question's user, then dreamed once:
a light pass over every session, oldest first, then one deep pass. In real use dreaming runs after each
session; ingesting the whole haystack first changes when dreaming happens, not what it sees. Builds are
cached on disk and shared by every run on the same data and model, so the ablations reuse the main run's
builds.

## Grading

**Judge.** The benchmark's official judge prompts, copied verbatim from its evaluation script (one template
per question type, plus the abstention template), and its official parse: the answer counts as correct when
`yes` appears in the judge's reply. `tests/test_eval.py` checks the templates.

**Deviations from the official protocol** (also written into every run's manifest):

- **Judge model.** `gpt-5.5` at low reasoning effort, not `gpt-4o-2024-08-06` at temperature 0. Reasoning
  models take no temperature. Scores are therefore comparable between systems in this report, but not
  directly with published LongMemEval numbers.
- **Judge output.** The judge replies through this system's structured-output call, so its yes/no text
  arrives inside a JSON field. The text is parsed exactly as the official script does.
- **Dreaming timing.** Each haystack is ingested whole, then dreamed once (see above).
- **Turn ids.** Empty turns are dropped. Turn ids are `<session>:t<index>` over the turns that remain, and
  gold evidence ids are computed on the same scheme.

## Metrics

| Metric | Definition |
|---|---|
| Accuracy | Share of questions the judge marks correct, overall, for answerable questions, and per type |
| Abstention accuracy | Accuracy on the `_abs` questions |
| Citation precision and recall, session level | Cited sessions against `answer_session_ids` (answerable questions; systems that cite) |
| Citation precision and recall, turn level | Cited turns against turns marked `has_answer` |
| Evidence reaching the model | Share of the evidence sessions that appear anywhere in what the model was shown (retrieval systems) |
| Latency | Wall-clock per answer, p50 and p95, including retrieval |
| Tokens and cost per question | Uncached input, cached input and output tokens for answering; cost if `pricing` is set |
| Memory build | Per question: time, model calls, tokens and cost to ingest and dream (once per user, before any question) |
| Significance | For each system against `ours`: paired bootstrap 95% interval of the accuracy difference (10,000 resamples) and an exact McNemar test |

With 60 questions, only large differences will be significant. Read the per-type numbers as directions, not
findings.

## Running it

```bash
uv run agent-memory eval plan                         # sizes and a token estimate; downloads the data; no model calls
uv run agent-memory eval run                          # main comparison (asks before spending; --yes to skip)
uv run agent-memory eval run --config evals/ablations.toml
uv run agent-memory eval report runs/longmemeval-s-60 # rebuild results.json and report.md from the raw files
uv run agent-memory --llm offline eval run --config evals/smoke.toml   # the whole pipeline, offline, free
```

Settings live in TOML (`evals/longmemeval.toml`, `evals/ablations.toml`, `evals/smoke.toml`). Command-line
flags `--name`, `--dataset`, `--n` and `--systems` override them.

**Outputs**, under `runs/` (git-ignored):

```
runs/<name>/
  manifest.json           config, dataset file + SHA-256 + revision, sampled question ids, git commit, deviations
  raw/<system>.jsonl      one answer per question: text, citations, evidence shown, tokens, latency, step timings
  grades/<system>.jsonl   the judge's reply and verdict per answer
  results.json            every metric (served to the web console's Evaluation tab)
  report.md               the tables
runs/_memory/<dataset>-<backend>-<model>/<build>/<question>.db   memory builds, shared between runs
```

- **Resumable.** A run continues where it stopped: answered questions are skipped, failed ones retried, and
  only new answers graded.
- **Rebuildable.** `eval report` recomputes everything from the raw files without any model call.
- **Guarded.** A run directory refuses a different sample or model. Use a new `name`.

## Cost

`eval plan` estimates input tokens before anything is spent. For the 60-question sample of `longmemeval_s`:

| Part | Estimated input tokens |
|---|---|
| Memory builds for `ours` (about 48 light-pass calls per question, plus the deep pass) | about 11.8M |
| `full-context` answers | about 7.2M |
| `ours` answers (evidence, instructions, grounding check) | about 0.7M |
| `rag-turns`, `no-memory`, grading | about 0.3M |
| **Main run total** | **about 20M** |
| Ablations, after the main run (builds reused) | about 4.5M |

Output and reasoning tokens come on top. Prompt caching lowers the real cost: the instructions and the
injected context are stable prefixes. Wall-clock time is dominated by the memory builds: the light pass
processes one user's sessions in order, so each build is about 48 sequential model calls. Questions run in
parallel (`concurrency`).

To report dollars, add the provider's current prices to the config under `[pricing."gpt-5.5"]` (`input`,
`cached_input`, `output`, per million tokens).

## Results

Not run yet with the real model. The offline smoke run (`evals/smoke.toml`) exercises every step: sampling,
memory builds, six systems, grading, statistics and the report. Its numbers come from a rule-based stub and
say nothing about memory quality.

## Code

| File | Does |
|---|---|
| `eval/dataset.py` | pinned download with hash check, loading, stratified sampling, conversion to sessions |
| `eval/systems.py` | the systems and ablations; memory builds; per-question token accounting |
| `eval/grader.py` | the official judge prompts and parse |
| `eval/metrics.py`, `eval/stats.py` | metrics, paired bootstrap and McNemar |
| `eval/run.py` | orchestration: plan, answer, grade (parallel, resumable) |
| `eval/report.py` | `results.json` and `report.md` from the raw files |
| `tests/test_eval.py` | offline end-to-end run on a small dataset in the official format |
