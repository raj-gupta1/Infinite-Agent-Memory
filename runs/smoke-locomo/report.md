# LoCoMo results: smoke-locomo

Dataset `locomo10.json` (revision `cbfbc1dba6`, SHA-256 `79fa87e90f04…`), 20 questions (seed 7, stratified by type). Answer model `offline stub`, judge `offline stub`. Code commit `0a7060bbb9`.

## Accuracy

| System | Accuracy | Answerable | F1 | adversarial | multi-hop | open-domain | single-hop | temporal | Errors |
|---|---|---|---|---|---|---|---|---|---|
| no-memory | **25.0%** (20) | 6.2% | 0.000 | 100.0% (4) | 0.0% (3) | 50.0% (2) | 0.0% (8) | 0.0% (3) | 0 |
| full-context | **15.0%** (20) | 18.8% | 0.043 | 0.0% (4) | 0.0% (3) | 50.0% (2) | 25.0% (8) | 0.0% (3) | 0 |
| rag-turns | **15.0%** (20) | 18.8% | 0.044 | 0.0% (4) | 0.0% (3) | 50.0% (2) | 25.0% (8) | 0.0% (3) | 0 |
| ours | **0.0%** (20) | 0.0% | 0.027 | 0.0% (4) | 0.0% (3) | 0.0% (2) | 0.0% (8) | 0.0% (3) | 0 |

## Compared with `ours` (paired, same questions)

| System | Δ accuracy (ref − system) | 95% bootstrap CI | McNemar p | only ref right / only system right |
|---|---|---|---|---|
| no-memory | -25.0% | [-45.0%, -10.0%] | 0.0625 | 0 / 5 |
| full-context | -15.0% | [-30.0%, 0.0%] | 0.25 | 0 / 3 |
| rag-turns | -15.0% | [-30.0%, 0.0%] | 0.25 | 0 / 3 |

## Citations (answerable questions)

Session level: cited sessions vs the benchmark's evidence sessions. Turn level: cited turns vs turns marked `has_answer`.

| System | Answers citing | Session precision | Session recall | Turn precision | Turn recall |
|---|---|---|---|---|---|
| ours | 16/16 | 28.1% | 39.1% | 9.4% | 14.1% |

## Retrieval, latency, tokens

| System | Evidence sessions reaching the model | Latency p50 / p95 | Input tokens / question (uncached + cached) | Output / question | Cost / question |
|---|---|---|---|---|---|
| no-memory | — | — / 0.6 ms | 0 + 0 | 0 | — |
| full-context | — | 2.2 / 2.7 ms | 0 + 0 | 0 | — |
| rag-turns | 75.0% | 40.4 / 54.3 ms | 0 + 0 | 0 | — |
| ours | 45.3% | 104.9 / 128.0 ms | 0 + 0 | 0 | — |

## Deviations from the official protocol

- LoCoMo scoring follows Mem0's published method: its binary judge prompt (mem0ai/memory-benchmarks, Apache-2.0, commit 4b61c5d) on categories 1-4, run with the configured judge model. That judge is lenient (partial lists, dates within 14 days and durations within 50% count as correct), so token F1 is reported next to it.
- Token F1 follows LoCoMo's evaluation (normalised token overlap) without its stemming step.
- Adversarial questions (category 5) have no gold answer; they are graded with LongMemEval's abstention prompt (right when the response says the conversation never mentions it) and reported separately.
- Both speakers' turns are ingested as user turns prefixed with the speaker's name; image captions are kept as text. The question date is the last session's date.
- All systems answer with the same model (config `model`), so differences come from memory, not the model.

> **Offline smoke run.** The model and the judge are the deterministic stub: these numbers test the
> pipeline, not memory quality. Do not report them.
