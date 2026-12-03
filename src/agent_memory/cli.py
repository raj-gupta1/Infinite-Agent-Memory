"""Command-line entry point: `agent-memory <command>`.

A thin layer: parse arguments, build a MemorySystem (app.py), call one use
case, print the result. No memory logic lives here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

from . import __version__
from .app import MemorySystem, for_each_user
from .config import Settings, load_dotenv
from .domain import Answer, Session
from .ingestion import log_turn
from .logs import setup_logging
from .storage import MemoryStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-memory", description="Persistent, provenance-first agent memory.")
    parser.add_argument("--version", action="version", version=f"agent-memory {__version__}")
    parser.add_argument("--db", help="memory database (default: $AGENT_MEMORY_DB or .memory/memory.db)")
    parser.add_argument("--llm", choices=["openai", "anthropic", "offline"], help="model backend (default: openai)")
    parser.add_argument("--retrieval", choices=["hybrid", "bm25", "vector"], help="retrieval mode (default: hybrid)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("config", help="print the resolved configuration")

    p = sub.add_parser("ingest", help="load sessions (JSON or JSONL) into the transcript layer")
    p.add_argument("path")

    p = sub.add_parser("stats", help="count what memory holds")
    p.add_argument("--user", help="limit to one user")

    p = sub.add_parser("dream", help="run the Dreaming agent")
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--user", help="one user")
    who.add_argument("--all-users", action="store_true", help="every user, in parallel")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--light-only", action="store_true", help="extract notes only")
    mode.add_argument("--auto", action="store_true", help="let the scheduler decide whether a deep pass is due")
    mode.add_argument("--plan", action="store_true", help="estimate the work and input tokens of a run now, without running it")
    mode.add_argument("--collect", action="store_true",
                      help="finish scheduled deep passes whose Batch API results are back (AGENT_MEMORY_DEEP_BATCH_API)")

    p = sub.add_parser("index", help="embed new or changed turns, notes and pages for vector search")
    p.add_argument("--user", help="one user (default: every user)")

    p = sub.add_parser("notes", help="list a user's memory notes")
    p.add_argument("--user", required=True)
    p.add_argument("--all", action="store_true", help="include superseded and retracted notes")

    p = sub.add_parser("note", help="one note, its source turns and its version history")
    p.add_argument("note_id")

    p = sub.add_parser("core", help="a user's injected context")
    p.add_argument("--user", required=True)

    p = sub.add_parser("pages", help="a user's wiki pages")
    p.add_argument("--user", required=True)

    p = sub.add_parser("graph", help="a user's memory graph: entities and dated relations")
    p.add_argument("--user", required=True)
    p.add_argument("--query", help="show only the neighbourhood of what this text mentions")
    p.add_argument("--all", action="store_true", help="include superseded and retracted relations")

    p = sub.add_parser("skills", help="procedural memory: list, show, approve, reject or sync skills")
    p.add_argument("action", choices=["list", "show", "approve", "reject", "sync"])
    p.add_argument("target", nargs="?", help="skill name (show) or skill id like K4 (approve, reject)")
    p.add_argument("--user", default="*", help="user (default: '*', the built-in skills)")
    p.add_argument("--all", action="store_true", help="list: include proposed, rejected and superseded versions")

    p = sub.add_parser("forget", help="delete a session or a whole user, and everything derived from it")
    p.add_argument("--user", required=True)
    p.add_argument("--session", help="one session (default: the whole user)")
    p.add_argument("--yes", action="store_true", help="actually delete (without it: a dry run that only reports)")

    p = sub.add_parser("eval", help="LongMemEval: plan, run (answer + grade + report) or rebuild a report")
    p.add_argument("action", choices=["plan", "run", "report", "download"])
    p.add_argument("target", nargs="?", help="report: the run directory (e.g. runs/longmemeval)")
    p.add_argument("--config", default=DEFAULT_EVAL_CONFIG,
                   help="eval settings: a TOML path, or a name in evals/ (e.g. locomo-5 for evals/locomo-5.toml)")
    p.add_argument("--name", help="run name (directory under runs/)")
    p.add_argument("--dataset", choices=["oracle", "s", "m", "locomo"], help="benchmark file (LongMemEval oracle|s|m, or locomo)")
    p.add_argument("--n", type=int, help="questions to sample, stratified by type (0 = all); a partial run gets its own "
                                         "name (e.g. locomo-n10) unless --name is given")
    p.add_argument("--types", help="comma-separated question types to sample from (e.g. temporal,multi-hop)")
    p.add_argument("--questions", help="comma-separated question ids to run exactly (e.g. conv-26-q53,conv-42-q252)")
    p.add_argument("--conversations", help="comma-separated LoCoMo conversations to sample from (e.g. conv-26,conv-42): "
                                           "fewer memories to build, so a first run is much cheaper")
    p.add_argument("--systems", help="comma-separated systems to run")
    p.add_argument("--yes", action="store_true", help="run: skip the confirmation (model calls cost money)")

    p = sub.add_parser("serve", help="run the HTTP API (FastAPI); docs at /docs and a web console at /ui")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    sub.add_parser("openapi", help="print the HTTP API's OpenAPI schema (JSON)")

    p = sub.add_parser("ask", help="answer one question from memory, with citations")
    p.add_argument("--user", required=True)
    p.add_argument("question")
    p.add_argument("--now", help="current date to reason with (ISO 8601; default: today)")
    p.add_argument("--json", action="store_true", help="print the full answer record")

    p = sub.add_parser("chat", help="a live session: memory is used, turns are logged, dreaming is scheduled at the end")
    p.add_argument("--user", required=True)
    p.add_argument("--session", help="session id (default: chat-<timestamp>)")
    p.add_argument("--message", action="append", help="send this message instead of reading stdin (repeatable)")
    p.add_argument("--dream", choices=["auto", "none", "light", "deep"], default="auto",
                   help="what to run when the session ends (default: let the scheduler decide)")

    p = sub.add_parser("trace", help="an answer's claims and the source turns behind each one")
    p.add_argument("answer_id", nargs="?", help="answer id like A3 (default: the latest)")
    p.add_argument("--pipeline", action="store_true", help="also show each pipeline step with its timing")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    return Settings.from_env(db_path=args.db, llm=args.llm, retrieval=args.retrieval)


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("AGENT_MEMORY_DOTENV", "1") != "0":
        load_dotenv()  # local .env; never overrides variables already set
    args = build_parser().parse_args(argv)
    if args.command not in ("config", "openapi", "serve"):  # serve sets it up at startup, after uvicorn
        setup_logging(stderr=args.command != "eval")  # eval prints its own progress; the file still gets it
    settings = settings_from_args(args)
    if args.command == "config":
        print(json.dumps(settings.to_dict(), indent=2))
        return 0
    if args.command == "dream" and args.all_users:
        return dream_all(settings, args)
    if args.command == "eval":
        return cmd_eval(args)
    if args.command in ("serve", "openapi"):
        from .api import create_app

        app = create_app(settings)
        if args.command == "openapi":
            print(json.dumps(app.openapi(), indent=2))
            return 0
        import uvicorn

        print(f"\n  Agent Memory: http://{args.host}:{args.port}/ui   (API docs: /docs)")
        print(f"  backend {settings.llm}, model {settings.resolved_model()}, embedder {settings.resolved_embedder()}, "
              f"database {settings.db_path}")
        missing = settings.missing_credentials()
        if missing:
            print(f"  WARNING: {', '.join(missing)} is not set, so model calls will fail. Put it in .env, "
                  "or run with --llm offline (stub model).")
        print()
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    with MemorySystem(settings) as system:
        handler = COMMANDS[args.command]
        return handler(system, args)


# ---------------------------------------------------------------------- commands

DEFAULT_EVAL_CONFIG = "evals/longmemeval.toml"


def resolve_eval_config(value: str) -> Path | None:
    """A path, or a config name in evals/ ("locomo-5" -> evals/locomo-5.toml). A config that cannot be found is an
    error, never a silent fallback to the defaults (a 60-question LongMemEval run); only the default path may be
    missing (for example outside the project folder), and then the built-in defaults apply."""
    for candidate in (Path(value), Path("evals") / value, Path("evals") / f"{value}.toml"):
        if candidate.is_file():
            return candidate
    if value == DEFAULT_EVAL_CONFIG:
        return None
    known = ", ".join(sorted(p.stem for p in Path("evals").glob("*.toml"))) or "none (run from the project folder)"
    raise FileNotFoundError(f"no eval config {value!r}; configs in evals/: {known}")


def cmd_eval(args: argparse.Namespace) -> int:
    from .eval import EvalConfig
    from .eval.dataset import download
    from .eval.report import build_report
    from .eval.run import blockers, plan, run

    if args.action == "report":
        if not args.target:
            print("eval report needs the run directory, e.g. runs/longmemeval", file=sys.stderr)
            return 2
        build_report(Path(args.target))
        print((Path(args.target) / "report.md").read_text())
        return 0
    split = lambda value: [x.strip() for x in value.split(",") if x.strip()] if value else None  # noqa: E731
    try:
        config_path = resolve_eval_config(args.config)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    config = EvalConfig.load(config_path, dataset=args.dataset, llm=args.llm,
                             systems=split(args.systems))
    config = config.partial(n=args.n, types=split(args.types), question_ids=split(args.questions),
                            conversations=split(args.conversations), name=args.name)
    if args.action == "download":
        print(download(config.dataset, config.data_dir))
        return 0
    summary = plan(config)
    print(json.dumps(summary, indent=2))
    if args.action == "plan":
        return 0
    problems = blockers(config)
    if problems:
        print("cannot run: " + "; ".join(problems), file=sys.stderr)
        return 1
    if config.llm != "offline" and not args.yes:
        answer = input(f"\nThis makes real model calls ({config.model}; judge {config.grader_model}), roughly "
                       f"{summary['estimated_input_tokens_total']:,} input tokens plus outputs. Continue? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("cancelled")
            return 1
    run(config, progress=lambda line: print(line, flush=True))
    print((config.run_dir / "report.md").read_text())
    return 0


def cmd_ingest(system: MemorySystem, args: argparse.Namespace) -> int:
    print(json.dumps(system.ingest(args.path).as_dict(), indent=2))
    return 0


def cmd_stats(system: MemorySystem, args: argparse.Namespace) -> int:
    users = [args.user] if args.user else system.store.transcripts.list_users()
    out = {u: {t: system.store.count(t, u) for t in ("sessions", "turns", "notes", "pages", "answers")} for u in users}
    print(json.dumps(out, indent=2))
    return 0


def _dream_one(system: MemorySystem, user: str, args: argparse.Namespace) -> dict:
    if args.plan:
        return {"user": user, "plan": system.dreamer.estimate(user)}
    if args.auto:
        outcome = system.end_session(user)
        return {"user": user, "schedule": outcome.as_dict()}
    if args.collect:
        runs = system.collect_batches(user)
        return {"user": user, "runs": [r.as_dict() for r in runs],
                "waiting": [b.as_dict() for b in system.store.batches.pending(user)]}
    runs = system.dream(user, deep=not args.light_only)
    return {"user": user, "runs": [r.as_dict() for r in runs]}


def cmd_dream(system: MemorySystem, args: argparse.Namespace) -> int:
    out = _dream_one(system, args.user, args)
    if not args.plan:
        out["usage"] = system.usage()
    print(json.dumps(out, indent=2))
    return 0


def dream_all(settings: Settings, args: argparse.Namespace) -> int:
    with MemoryStore(settings.db_path) as store:
        users = store.transcripts.list_users()
    results = for_each_user(settings, users, lambda system, user: _dream_one(system, user, args))
    print(json.dumps({"users": len(users), "results": results}, indent=2))
    return 0


def cmd_index(system: MemorySystem, args: argparse.Namespace) -> int:
    if system.index is None:
        print("vector search is off (retrieval=bm25 or embedder=none)", file=sys.stderr)
        return 1
    users = [args.user] if args.user else system.store.transcripts.list_users()
    out = {"model": system.index.model, "indexed": {u: system.sync_index(u) for u in users}, "usage": system.usage()}
    print(json.dumps(out, indent=2))
    return 0


def cmd_notes(system: MemorySystem, args: argparse.Namespace) -> int:
    for n in system.store.notes.for_user(args.user, status=None if args.all else "active"):
        flags = "" if n.status == "active" else f" [{n.status}]"
        date = f" ({n.event_date})" if n.event_date else ""
        print(f"{n.id:>6}  {n.entity}: {n.text}{date}{flags}  <- {', '.join(n.source_turn_ids)}")
    return 0


def cmd_note(system: MemorySystem, args: argparse.Namespace) -> int:
    store = system.store
    note = store.notes.get(args.note_id)
    if note is None:
        print(f"no note {args.note_id}", file=sys.stderr)
        return 1
    print(note.model_dump_json(indent=2))
    print("\nSource turns:")
    for t in store.transcripts.get_turns(note.source_turn_ids):
        print(f"  [{t.id}] {t.role} ({t.ts}): {t.content}")
    print("\nHistory:")
    for h in store.notes.history(note.id):
        print(f"  v{h['version']} {h['op']} by {h['run_id']} at {h['at']}: {h['note']['text']} [{h['note']['status']}]")
    return 0


def cmd_core(system: MemorySystem, args: argparse.Namespace) -> int:
    core = system.store.core.get(args.user)
    print(f"(version {core.version}, run {core.run_id})\n{core.body}" if core else "(no injected context yet)")
    return 0


def cmd_pages(system: MemorySystem, args: argparse.Namespace) -> int:
    for page in system.store.pages.for_user(args.user):
        print(f"## {page.title}  ({page.id}, v{page.version})\n{page.body}\n")
    return 0


def cmd_graph(system: MemorySystem, args: argparse.Namespace) -> int:
    graph = system.store.graph
    if args.query:
        relations = graph.neighbourhood(args.user, args.query, hops=system.settings.graph_hops)
    else:
        relations = graph.relations_for_user(args.user, status=None if args.all else "active")
        entities = graph.entities_for_user(args.user)
        print(f"{len(entities)} entities: " + ", ".join(
            e.name + (f" (aka {', '.join(a for a in e.aliases if a != e.name.lower())})" if len(e.aliases) > 1 else "")
            for e in entities))
    for r in relations:
        hop = f"hop {r.hop}  " if args.query else ""
        print(f"{r.id:>6}  {hop}{r.render()}  <- {r.note_id}: {', '.join(r.source_turn_ids)}")
    return 0


def cmd_skills(system: MemorySystem, args: argparse.Namespace) -> int:
    repo = system.store.skills
    if args.action == "sync":
        added = system.seed_skills()
        print(f"{len(added)} built-in skill(s) added or updated from {system.settings.skills_dir}")
        return 0
    if args.action == "list":
        skills = repo.list(args.user) if args.all else (repo.active_for(args.user) if args.user != "*" else repo.list("*", statuses=("active",)))
        for k in skills:
            where = "built-in" if k.is_global else k.origin
            print(f"{k.id:>5}  {k.name} v{k.version} [{k.status}, {where}]  {k.description}")
        return 0
    if not args.target:
        print("give a skill name (show) or id (approve, reject)", file=sys.stderr)
        return 1
    if args.action == "show":
        skill = repo.get(args.target) or repo.find_active(args.user, args.target)
        if skill is None:
            print(f"no skill {args.target}", file=sys.stderr)
            return 1
        print(f"{skill.name} ({skill.id}, v{skill.version}, {skill.status}, {skill.origin})\nWhen: {skill.description}\n\n{skill.body}")
        if skill.source_note_ids:
            print("\nLearned from: " + "; ".join(f"{n.id} {n.text} <- {', '.join(n.source_turn_ids)}"
                                               for n in system.store.notes.get_many(skill.source_note_ids)))
        if skill.gate_report:
            print("\nGate report: " + json.dumps(skill.gate_report, indent=2))
        return 0
    skill = repo.get(args.target)
    if skill is None or skill.status != "proposed":
        print(f"{args.target} is not a pending proposal", file=sys.stderr)
        return 1
    report = {**skill.gate_report, "decision": f"manual {args.action}"}
    done = repo.activate(skill.id, report) if args.action == "approve" else repo.reject(skill.id, report)
    print(f"{done.id} {done.name} v{done.version} is now {done.status}")
    return 0


def cmd_forget(system: MemorySystem, args: argparse.Namespace) -> int:
    try:
        report = system.forget(args.user, args.session, dry_run=not args.yes)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(report.as_dict(), indent=2))
    if not args.yes:
        print("dry run: nothing was deleted (add --yes to delete)", file=sys.stderr)
    return 0


def cmd_ask(system: MemorySystem, args: argparse.Namespace) -> int:
    answer = system.ask(args.user, args.question, now=args.now)
    print(answer.model_dump_json(indent=2) if args.json else render_answer(answer))
    return 0


def cmd_trace(system: MemorySystem, args: argparse.Namespace) -> int:
    store = system.store
    answer_id = args.answer_id or store.answers.latest_id()
    record = store.answers.get(answer_id) if answer_id else None
    if record is None:
        print("no such answer", file=sys.stderr)
        return 1
    print(render_trace(store, record))
    if args.pipeline:
        print("\n" + render_pipeline(record.get("pipeline") or []))
    return 0


def cmd_chat(system: MemorySystem, args: argparse.Namespace) -> int:
    store = system.store
    now = datetime.now(timezone.utc).replace(microsecond=0)
    session = Session(id=args.session or f"chat-{now.strftime('%Y%m%dT%H%M%S')}", user_id=args.user, started_at=now.isoformat())
    history = store.transcripts.session_turns(session.id) if store.transcripts.get_session(session.id) else []
    messages = iter(args.message) if args.message else None
    print(f"session {session.id} (user {args.user}); type 'exit' to end")
    while True:
        if messages is not None:
            text = next(messages, None)
            if text is None:
                break
            print(f"you> {text}")
        else:
            try:
                text = input("you> ")
            except EOFError:
                break
        if text.strip().lower() in {"exit", "quit"}:
            break
        if not text.strip():
            continue
        user_turn = log_turn(store, session, "user", text)
        answer = system.agent.answer(args.user, text, now=session.started_at, history=history, current_turn=user_turn)
        compaction = (system.store.answers.get(answer.id) or {}).get("compaction") or {}
        if compaction.get("compacted_now"):
            print(f"(context compacted: {compaction['summarised_turns']} earlier turns now summarised, with citations)")
        print("agent> " + render_answer(answer).replace("\n", "\n       "))
        history += [user_turn, log_turn(store, session, "assistant", answer.answer)]
    if not history or args.dream == "none":
        return 0
    if args.dream == "auto":
        outcome = system.end_session(args.user)
        print(f"session ended; dreaming: light={outcome.decision.light}, deep={outcome.decision.deep} ({outcome.decision.reason})")
        return 0
    runs = system.dream(args.user, deep=args.dream == "deep") if args.dream == "deep" else [system.dreamer.light_pass(args.user)]
    if args.dream == "light":
        system.sync_index(args.user)
    summary = ", ".join(f"{r.kind}: +{r.added} notes, {r.superseded} superseded, {r.pages} pages" for r in runs)
    print(f"session ended; dreaming ran ({summary})")
    return 0


COMMANDS = {
    "ingest": cmd_ingest, "stats": cmd_stats, "dream": cmd_dream, "index": cmd_index, "notes": cmd_notes,
    "note": cmd_note, "core": cmd_core, "pages": cmd_pages, "graph": cmd_graph, "skills": cmd_skills, "forget": cmd_forget, "ask": cmd_ask, "trace": cmd_trace, "chat": cmd_chat,
}


# ---------------------------------------------------------------------- rendering

def render_answer(answer: Answer) -> str:
    lines = [answer.answer, ""]
    for i, claim in enumerate(answer.claims, 1):
        lines.append(f"  [{i}] {claim.text}  <- {', '.join(claim.turn_ids)}")
    if answer.rejected_claims:
        lines.append(f"  ({len(answer.rejected_claims)} statement(s) removed by the provenance check; see trace)")
    lines.append(f"  answer id: {answer.id}  (agent-memory trace {answer.id})")
    return "\n".join(lines)


def render_trace(store: MemoryStore, record: dict) -> str:
    out = [f"Answer {record['id']} for {record['user_id']} at {record['asked_at']}",
           f"Q: {record['question']}", f"A: {record['answer']}", ""]
    if record.get("model_answer") and record["model_answer"] != record["answer"]:
        out += [f"Model's original answer (before provenance check): {record['model_answer']}", ""]
    support = record.get("claim_support") or []
    for i, claim in enumerate(record.get("claims", [])):
        score = f" (lexical support {support[i]})" if i < len(support) else ""
        out.append(f"Claim {i + 1}: {claim['text']}{score}")
        for turn in store.transcripts.get_turns(claim["turn_ids"]):
            session = store.transcripts.get_session(turn.session_id)
            when = turn.ts or (session.started_at if session else None) or "date unknown"
            out.append(f"    [{turn.id}] session {turn.session_id}, {when}, {turn.role}: {turn.content}")
        notes = store.notes.from_turns(claim["turn_ids"])
        if notes:
            out.append("    notes from these turns: " + "; ".join(f"{n.id} ({n.status}) {n.text}" for n in notes))
    for claim in record.get("rejected_claims", []):
        out.append(f"Removed before the user saw it: {claim['text']}  (cited {claim['turn_ids'] or 'nothing'}; "
                   f"{claim.get('reason') or 'no supporting turn'})")
    grounding = record.get("grounding") or {}
    if grounding:
        out.append(f"Grounding check: {grounding.get('status')}" + (f" ({grounding.get('error')})" if grounding.get("error") else ""))
    out += ["", f"Evidence shown to the model: {len(record.get('evidence_turn_ids', []))} turns, "
                f"{len(record.get('evidence_note_ids', []))} notes; injected context version {record.get('core_version')}"]
    for call in record.get("tool_calls", []):
        out.append(f"Tool call: {call}")
    return "\n".join(out)


def _step_summary(event: dict) -> str:
    d = event.get("data", {})
    step = event["step"]
    if step == "signals":
        return "; ".join(f"{kind}: " + ", ".join(f"{r['signal']} {len(r['ids'])}" for r in lists)
                         for kind, lists in d.get("rankings", {}).items()) + f"; {len(d.get('relations', []))} graph relations"
    if step == "fusion":
        return (f"{len(d.get('notes', []))} notes, {len(d.get('pages', []))} pages, {len(d.get('turns', []))} turns "
                f"({d.get('used_tokens')}/{d.get('budget_tokens')} tokens)")
    if step == "context":
        return ", ".join(f"{b['name']} {b['tokens']}t" for b in d.get("blocks", []))
    if step == "model":
        u = d.get("usage", {})
        return f"{d.get('model')}: {len(d.get('segments', []))} segments, {d.get('tool_calls', 0)} tool calls, usage {u}"
    if step == "check":
        return f"{len(d.get('segments', []))} segments, {d.get('removed', 0)} removed"
    if step == "ground":
        return f"{d.get('status')}, {len(d.get('removed', []))} removed"
    if step == "session":
        return (f"{d.get('history_turns')} turns; window {d.get('window_turns')}, summarised {d.get('summarised_turns')}"
                + (" (compacted now)" if d.get("compacted_now") else ""))
    if step == "tool":
        return f"{d.get('tool')} {d.get('args')}"
    if step == "answer":
        return ("abstained: " if d.get("abstained") else "") + (d.get("answer") or "")[:100]
    return ""


def render_pipeline(events: list[dict]) -> str:
    if not events:
        return "Pipeline: not recorded for this answer"
    out = ["Pipeline:"]
    for e in events:
        took = e.get("data", {}).get("duration_ms")
        out.append(f"  {e['at_ms']:>8.1f} ms  {e['title']:<22}" + (f" [{took} ms]" if took is not None else "")
                   + (f"  {_step_summary(e)}" if _step_summary(e) else ""))
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
