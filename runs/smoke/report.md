# LongMemEval results: smoke

Dataset `longmemeval_oracle.json` (revision `98d7416c24`, SHA-256 `821a2034d219…`), 12 questions (seed 7, stratified by type). Answer model `offline stub`, judge `offline stub`. Code commit `78bbbffb3f`.

## Accuracy

| System | Accuracy | Answerable | abstention | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| no-memory | **8.3%** (12) | 0.0% | 100.0% (1) | 0.0% (2) | 0.0% (3) | 0.0% (1) | 0.0% (1) | 0.0% (1) | 0.0% (3) | 0 |
| full-context | **33.3%** (12) | 36.4% | 0.0% (1) | 50.0% (2) | 0.0% (3) | 100.0% (1) | 0.0% (1) | 100.0% (1) | 33.3% (3) | 0 |
| rag-turns | **33.3%** (12) | 36.4% | 0.0% (1) | 50.0% (2) | 0.0% (3) | 100.0% (1) | 0.0% (1) | 100.0% (1) | 33.3% (3) | 0 |
| ours | **8.3%** (12) | 9.1% | 0.0% (1) | 0.0% (2) | 0.0% (3) | 100.0% (1) | 0.0% (1) | 0.0% (1) | 0.0% (3) | 0 |
| ours-no-dreaming | **8.3%** (12) | 9.1% | 0.0% (1) | 0.0% (2) | 0.0% (3) | 100.0% (1) | 0.0% (1) | 0.0% (1) | 0.0% (3) | 0 |
| ours-bm25 | **8.3%** (12) | 9.1% | 0.0% (1) | 0.0% (2) | 0.0% (3) | 100.0% (1) | 0.0% (1) | 0.0% (1) | 0.0% (3) | 0 |

## Compared with `ours` (paired, same questions)

| System | Δ accuracy (ref − system) | 95% bootstrap CI | McNemar p | only ref right / only system right |
|---|---|---|---|---|
| no-memory | 0.0% | [-25.0%, 25.0%] | 1.0 | 1 / 1 |
| full-context | -25.0% | [-50.0%, 0.0%] | 0.25 | 0 / 3 |
| rag-turns | -25.0% | [-50.0%, 0.0%] | 0.25 | 0 / 3 |
| ours-no-dreaming | 0.0% | [0.0%, 0.0%] | 1.0 | 0 / 0 |
| ours-bm25 | 0.0% | [0.0%, 0.0%] | 1.0 | 0 / 0 |

## Citations (answerable questions)

Session level: cited sessions vs the benchmark's evidence sessions. Turn level: cited turns vs turns marked `has_answer`.

| System | Answers citing | Session precision | Session recall | Turn precision | Turn recall |
|---|---|---|---|---|---|
| ours | 11/11 | 100.0% | 81.8% | 54.5% | 59.1% |
| ours-no-dreaming | 11/11 | 100.0% | 86.4% | 54.5% | 59.1% |
| ours-bm25 | 11/11 | 100.0% | 81.8% | 54.5% | 59.1% |

## Retrieval, latency, tokens

| System | Evidence sessions reaching the model | Latency p50 / p95 | Input tokens / question (uncached + cached) | Output / question | Cost / question |
|---|---|---|---|---|---|
| no-memory | — | — / 0.8 ms | 0 + 0 | 0 | — |
| full-context | — | 0.6 / 1.4 ms | 0 + 0 | 0 | — |
| rag-turns | 100.0% | 5.2 / 9.0 ms | 0 + 0 | 0 | — |
| ours | 100.0% | 9.8 / 14.8 ms | 0 + 0 | 0 | — |
| ours-no-dreaming | 100.0% | 5.2 / 12.8 ms | 0 + 0 | 0 | — |
| ours-bm25 | 100.0% | 6.8 / 12.3 ms | 0 + 0 | 0 | — |

## Memory builds (once per user, before any question)

| Build | Questions | Time | Model calls | Input tokens (uncached + cached) | Output | Notes | Cost |
|---|---|---|---|---|---|---|---|
| dreamed | 12 | 0.0 s | 4.6 | 0 + 0 | 0 | 10.6 | — |
| raw | 12 | 0.0 s | 0.0 | 0 + 0 | 0 | 0.0 | — |

## Deviations from the official protocol

- Judge: gpt-5.5 (low reasoning effort) instead of gpt-4o-2024-08-06 at temperature 0; official prompts and the official 'yes' parse, but the reply arrives in a JSON field.
- All systems answer with the same model (config `model`), so differences come from memory, not the model.
- Haystacks are ingested whole, then dreamed once (light pass oldest session first, then a deep pass), instead of dreaming after every session.
- Empty turns are dropped before ingestion; turn ids are '<session>:t<index>' over the kept turns.

> **Offline smoke run.** The model and the judge are the deterministic stub: these numbers test the
> pipeline, not memory quality. Do not report them.
