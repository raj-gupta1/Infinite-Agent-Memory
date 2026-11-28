"""Rebuild results.json and report.md from a run directory's raw files."""

from __future__ import annotations

import json
from pathlib import Path

from .config import EvalConfig
from .dataset import download, load_questions
from .metrics import cost, summarize
from .stats import bootstrap_diff, mcnemar
from .systems import merge_usage


def _load(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["question_id"]] = rec
    return out


def build_report(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg = manifest["config"]
    config = EvalConfig.load(None, **{k: v for k, v in cfg.items()})
    ids = manifest["question_ids"]
    questions = {q.question_id: q for q in load_questions(download(config.dataset, config.data_dir)) if q.question_id in set(ids)}

    rows_by_system: dict[str, list[dict]] = {}
    for system in config.systems:
        raw, grades = _load(run_dir / "raw" / f"{system}.jsonl"), _load(run_dir / "grades" / f"{system}.jsonl")
        rows = []
        for qid in ids:
            rec = dict(raw.get(qid) or {"question_id": qid, "error": "not answered"})
            g = grades.get(qid)
            same = g and not rec.get("error") and g.get("response") == rec.get("response")
            rec["correct"] = g["correct"] if same else None
            rec["f1"] = g.get("f1") if same else None
            rows.append(rec)
        rows_by_system[system] = rows
    summaries = {s: summarize(s, rows, questions, model=config.model, pricing=config.pricing) for s, rows in rows_by_system.items()}

    # memory builds: done once per question, reported separately (amortised over every later question in real use)
    builds = {}
    wanted = set(ids)
    for build_dir in sorted(config.memory_dir.glob("*")):
        infos = [json.loads(p.read_text()) for p in build_dir.glob("*.json") if p.stem in wanted]
        if infos:
            usage = merge_usage(*(i["usage"] for i in infos))
            c = cost(usage, config.model, config.pricing)
            builds[build_dir.name] = {"questions": len(infos), "seconds_mean": round(sum(i["seconds"] for i in infos) / len(infos), 1),
                                      "llm_calls_mean": round(sum(i["llm_calls"] for i in infos) / len(infos), 1),
                                      "tokens_per_question": {k: round(v / len(infos)) for k, v in usage.items()},
                                      "cost_per_question": round(c / len(infos), 4) if c is not None else None,
                                      "notes_mean": round(sum(i["counts"]["notes"] for i in infos) / len(infos), 1)}

    ref = config.reference
    comparisons = {}
    if ref in rows_by_system:
        for system, rows in rows_by_system.items():
            if system == ref:
                continue
            pairs = [(a["correct"], b["correct"]) for a, b in zip(rows_by_system[ref], rows)
                     if a["correct"] is not None and b["correct"] is not None]
            a, b = [p[0] for p in pairs], [p[1] for p in pairs]
            comparisons[system] = {"n": len(pairs), "bootstrap": bootstrap_diff(a, b), "mcnemar": mcnemar(a, b)}

    results = {"run": run_dir.name, "manifest": {k: v for k, v in manifest.items() if k != "question_ids"},
               "questions": len(ids), "systems": summaries, "memory_builds": builds,
               "reference": ref, "comparisons": comparisons}
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    (run_dir / "report.md").write_text(render_markdown(results, config))
    return results


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def render_markdown(results: dict, config: EvalConfig) -> str:
    m = results["manifest"]
    s = results["systems"]
    strata = sorted({k for v in s.values() for k in v["by_type"]})
    model = "offline stub" if config.llm == "offline" else config.model
    judge = "offline stub" if config.llm == "offline" else config.grader_model
    lines = [
        f"# {'LoCoMo' if config.dataset == 'locomo' else 'LongMemEval'} results: {results['run']}",
        "",
        f"Dataset `{m['dataset']['file']}` (revision `{m['dataset']['revision'][:10]}`, SHA-256 `{m['dataset']['sha256'][:12]}…`), "
        f"{results['questions']} questions (seed {config.seed}, stratified by type). Answer model `{model}`, "
        f"judge `{judge}`. Code commit `{(m.get('git_commit') or 'unknown')[:10]}`.",
        "",
        "## Accuracy",
        "",
        "| System | Accuracy | Answerable | F1 | " + " | ".join(strata) + " | Errors |",
        "|---|---|---|---|" + "---|" * len(strata) + "---|",
    ]
    for name, v in s.items():
        cells = [_pct(v["by_type"].get(k, {}).get("accuracy")) + f" ({v['by_type'].get(k, {}).get('n', 0)})" for k in strata]
        lines.append(f"| {name} | **{_pct(v['accuracy'])}** ({v['graded']}) | {_pct(v['accuracy_answerable'])} | "
                     f"{'—' if v.get('f1') is None else format(v['f1'], '.3f')} | "
                     + " | ".join(cells) + f" | {v['errors']} |")
    if results["comparisons"]:
        lines += ["", f"## Compared with `{results['reference']}` (paired, same questions)", "",
                  "| System | Δ accuracy (ref − system) | 95% bootstrap CI | McNemar p | only ref right / only system right |",
                  "|---|---|---|---|---|"]
        for name, c in results["comparisons"].items():
            b, mc = c["bootstrap"], c["mcnemar"]
            lines.append(f"| {name} | {_pct(b['diff'])} | [{_pct(b['low'])}, {_pct(b['high'])}] | {mc['p']} | {mc['only_a']} / {mc['only_b']} |")
    cite_rows = [(n, v) for n, v in s.items() if v.get("citations")]
    if cite_rows:
        lines += ["", "## Citations (answerable questions)", "",
                  "Session level: cited sessions vs the benchmark's evidence sessions. Turn level: cited turns vs turns marked `has_answer`.", "",
                  "| System | Answers citing | Session precision | Session recall | Turn precision | Turn recall |", "|---|---|---|---|---|---|"]
        for n, v in cite_rows:
            c = v["citations"]
            lines.append(f"| {n} | {c['answers_with_citations']}/{c['n']} | {_pct(c['session_precision'])} | {_pct(c['session_recall'])} | "
                         f"{_pct(c['turn_precision'])} | {_pct(c['turn_recall'])} |")
    lines += ["", "## Retrieval, latency, tokens", "",
              "| System | Evidence sessions reaching the model | Latency p50 / p95 | Input tokens / question (uncached + cached) | Output / question | Cost / question |",
              "|---|---|---|---|---|---|"]
    for n, v in s.items():
        t = v["answer_tokens_per_question"]
        lat = v["latency_ms"]
        lines.append(f"| {n} | {_pct(v['retrieval_session_recall'])} | {lat['p50'] or '—'} / {lat['p95'] or '—'} ms | "
                     f"{t.get('input_tokens', 0)} + {t.get('cache_read_input_tokens', 0)} | {t.get('output_tokens', 0)} | "
                     f"{'—' if v['answer_cost_per_question'] is None else '$' + format(v['answer_cost_per_question'], '.4f')} |")
    if results["memory_builds"]:
        lines += ["", "## Memory builds (once per user, before any question)", "",
                  "| Build | Questions | Time | Model calls | Input tokens (uncached + cached) | Output | Notes | Cost |", "|---|---|---|---|---|---|---|---|"]
        for n, b in results["memory_builds"].items():
            t = b["tokens_per_question"]
            lines.append(f"| {n} | {b['questions']} | {b['seconds_mean']} s | {b['llm_calls_mean']} | {t.get('input_tokens', 0)} + "
                         f"{t.get('cache_read_input_tokens', 0)} | {t.get('output_tokens', 0)} | {b['notes_mean']} | "
                         f"{'—' if b['cost_per_question'] is None else '$' + format(b['cost_per_question'], '.3f')} |")
    lines += ["", "## Deviations from the official protocol", ""] + [f"- {d}" for d in m.get("deviations", [])]
    if config.llm == "offline":
        lines += ["", "> **Offline smoke run.** The model and the judge are the deterministic stub: these numbers test the",
                  "> pipeline, not memory quality. Do not report them."]
    return "\n".join(lines) + "\n"
