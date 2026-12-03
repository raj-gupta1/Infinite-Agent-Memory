"""Answering with memory, with claim-level provenance.

For each user message:
  0. in a live chat, route the message to a topic thread (threads.py, no LLM
     call); a chat with several threads shows only the current one verbatim
  1. load the injected context (second cached prompt block)
  2. retrieve evidence (hybrid search within the token budget), searching
     with a standalone query (the message plus the previous one of its thread)
  3. ask the model for an answer plus claims citing turn ids; it may call
     memory_search for more evidence (and memory_write in a live chat)
  4. enforce provenance (provenance.py) and store an answer record that
     `agent-memory trace` can show later

Every step emits trace events (tracing.py): the session/compaction decision,
each retrieval signal and the fused evidence, the prompt blocks, tool calls,
the model's raw segments, the structural and grounding verdicts and the
final answer. They are stored with the answer as its "pipeline" and can be
streamed live (the web UI does).
"""

from __future__ import annotations

from datetime import datetime, timezone

from ..config import Settings, estimate_tokens
from ..domain import Answer, Skill, Turn
from ..llm import LLM, LLMError
from ..meter import CallMeter, metered
from ..retrieval import Evidence, Retriever, format_evidence
from ..storage import MemoryStore, now_iso
from ..tracing import Trace
from .prompts import ANSWER_INSTRUCTIONS, ANSWER_SCHEMA, GROUND_INSTRUCTIONS, GROUND_SCHEMA, skills_in_full, skills_index
from .provenance import apply_grounding, assemble, check_segments, checkable, grounding_request, segments_payload
from .compaction import Compactor, SessionContext, _tokens
from .threads import Routing, ThreadContext, ThreadRouter
from .tools import MemoryTools, history_messages


def injected_block(store: MemoryStore, user_id: str, learned_skills: list[Skill] | None = None) -> str | None:
    """Per-user context as one stable block: the injected briefing plus the
    index of this user's learned skills. Same bytes until dreaming changes it,
    so it stays a prompt-cache hit for the whole session."""
    parts = []
    core = store.core.get(user_id)
    if core is not None and core.body.strip():
        sources = "\n".join(f"[{n.id}] -> {', '.join(n.source_turn_ids)}" for n in store.notes.get_many(core.source_note_ids))
        parts.append(f"Injected context (memory briefing, version {core.version}):\n{core.body}\n\n"
                     f"Sources of the notes cited above (cite these turn ids):\n{sources or '(none)'}")
    if learned_skills:
        parts.append("Skills learned for this user (load with load_skill):\n" + skills_index(learned_skills))
    return "\n\n".join(parts) or None


class MemoryAgent:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings, retriever: Retriever):
        self.store = store
        self.llm = llm
        self.settings = settings
        self.retriever = retriever
        self.compactor = Compactor(store, llm, settings)
        self.threads = ThreadRouter(store, settings, retriever.index)

    def skills_for(self, user_id: str) -> list[Skill]:
        return self.store.skills.active_for(user_id) if self.settings.skills else []

    def instructions(self, skills: list[Skill]) -> str:
        """The frozen first prompt block: answer instructions plus the built-in skills.
        Global skills change only on deploy, so they belong here, shared by every user."""
        global_skills = [k for k in skills if k.is_global]
        text = ANSWER_INSTRUCTIONS
        if global_skills:
            if self.settings.inline_skills:  # in full: no load_skill round, and cached with the instructions
                text += "\n\nBuilt-in skills:\n\n" + skills_in_full(global_skills)
            else:
                text += "\n\nSkills index:\n" + skills_index(global_skills)
        return text

    def cached_prefix_tokens(self, user_id: str, session_tokens: int) -> int:
        """About how many tokens of the next prompt sit before the new message: the part the
        prompt cache serves while warm, and that is sent again in full once it has expired."""
        skills = self.skills_for(user_id)
        injected = injected_block(self.store, user_id, [k for k in skills if not k.is_global]) or ""
        return estimate_tokens(self.instructions(skills)) + estimate_tokens(injected) + session_tokens

    def answer(self, user_id: str, question: str, *, now: str | None = None, history: list[Turn] | None = None,
               current_turn: Turn | None = None, save: bool = True, skills: list[Skill] | None = None,
               trace: Trace | None = None) -> Answer:
        """Answer one message. In a live chat, `history` holds the session's
        earlier turns and `current_turn` the logged turn of this message;
        both are citable, and memory_write is offered. Pass a Trace with a
        sink to watch the pipeline as it runs; without one, the events are
        still recorded and stored with the answer."""
        with metered() as meter:  # every request made for this answer: compaction, embeddings, answer, grounding
            return self._answer(user_id, question, now=now, history=history, current_turn=current_turn, save=save,
                                skills=skills, trace=trace if trace is not None else Trace(), meter=meter)

    def _answer(self, user_id: str, question: str, *, now: str | None, history: list[Turn] | None,
                current_turn: Turn | None, save: bool, skills: list[Skill] | None, trace: Trace, meter: CallMeter) -> Answer:
        now = now or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        full_history = history or []
        trace.emit("message", "Message received", user_id=user_id, question=question, now=now,
                   turn_id=current_turn.id if current_turn else None)
        # Topic threads (live chats): which thread this message is in, and the search query.
        routing = (self.threads.route(user_id, full_history, current_turn, trace)
                   if current_turn is not None and self.settings.threads else None)
        view = self.threads.context(full_history, routing) if routing else None
        if view is not None:  # several threads: the current one verbatim, the others as one line each
            context = self._thread_session(full_history, view, routing, trace)
        else:  # in-session compaction: older turns of a long session become a cited running summary
            context = (self.compactor.prepare(full_history[0].session_id, full_history, trace) if full_history
                       else SessionContext(window=[]))
        history = context.window
        live = [*history, current_turn] if current_turn else list(history)
        live_ids = {t.id for t in live}
        session_ids = {t.id for t in full_history} | ({current_turn.id} if current_turn else set())
        query = routing.query if routing else question
        evidence = self.retriever.search(user_id, query, exclude_turn_ids=live_ids, trace=trace)
        shown = Evidence(turns=list(evidence.turns), notes=list(evidence.notes), pages=list(evidence.pages))

        core = self.store.core.get(user_id)
        if core:  # turns behind the injected context are citable too
            core_notes = self.store.notes.get_many(core.source_note_ids)
            evidence.merge(Evidence(turns=self.store.transcripts.get_turns(t for n in core_notes for t in n.source_turn_ids)))
        evidence.merge(Evidence(turns=live))  # the session's own turns are visible in the conversation
        if context.summary_turn_ids:  # turns the summary stands in for are citable (their text backs the grounding check)
            evidence.merge(Evidence(turns=self.store.transcripts.get_turns(context.summary_turn_ids)))

        skills = self.skills_for(user_id) if skills is None else skills  # an override lets the gate compare
        learned = [k for k in skills if not k.is_global]
        instructions = self.instructions(skills)
        loadable = learned if self.settings.inline_skills else skills  # load_skill is offered only for these
        tools = MemoryTools(self.store, self.retriever, self.settings, user_id, evidence,
                            session_ids if current_turn else set(), loadable, trace=trace,
                            hidden_threads=view.hidden if view else None)
        definitions = tools.definitions()
        label = f"User message [{current_turn.id}]" if current_turn else "User message"
        injected = injected_block(self.store, user_id, learned)
        topics = f"{self.threads.topic_hint(routing)}\n\n" if routing and routing.decision not in ("off", "first") else ""
        user_content = (f"Current date: {now}\n\nEvidence retrieved for this message:\n"
                        f"{format_evidence(self.store, shown)}\n\n{topics}{label}: {question}")
        messages = _with_summary(context, view.stubs if view else None)
        trace.emit(
            "context", "Prompt assembly",
            blocks=[  # in prompt order: stable prefix first, so prompt caching can reuse it
                {"name": "instructions", "tokens": estimate_tokens(instructions), "cache": "shared by every user (frozen)"},
                {"name": "injected", "tokens": estimate_tokens(injected or ""), "cache": "per user, until dreaming changes it",
                 "core_version": core.version if core else None, "text": injected},
                {"name": "session", "tokens": sum(estimate_tokens(m["content"]) for m in messages),
                 "cache": "grows within the session", "messages": len(messages), "summary": bool(context.summary),
                 "threads": len(view.hidden) + 1 if view else None},
                {"name": "message", "tokens": estimate_tokens(user_content), "cache": "volatile (never cached)"},
            ],
            skills_offered=[{"id": k.id, "name": k.name, "global": k.is_global} for k in skills],
            tools=[d["name"] for d in definitions], citable_turns=len(evidence.turn_ids),
            prompt={  # what the model is sent, in order (long texts are shortened for the trace)
                "instructions": instructions,
                "injected": injected or "",
                "session": [{"role": m["role"], "content": m["content"][:2000]} for m in messages],
                "message": user_content[:16000],
            },
        )
        with trace.span("model", "Answer model") as out:
            result = self.llm.structured(
                route="answer", instructions=instructions, injected=injected,
                user_content=user_content, history=messages, schema=ANSWER_SCHEMA, effort=self.settings.answer_effort,
                tools=definitions or None, tool_handler=tools.handle if definitions else None,
                max_tool_rounds=self.settings.max_tool_rounds,
                payload={"question": question, "evidence_turns": [t.model_dump() for t in evidence.turns],
                         "notes": [n.model_dump() for n in evidence.notes],
                         "routing": routing.as_dict() if routing else None},
            )
            out.update(model=result.model, usage=result.usage, stop_reason=result.stop_reason,
                       segments=result.data.get("segments", []), abstain=bool(result.data.get("abstain")),
                       tool_calls=len(tools.log))
        data = result.data
        topic = self.threads.apply_topic(routing, data.get("topic"), current_turn, trace) if routing else None
        turn_text = {t.id: t.content for t in evidence.turns}
        turn_dates = {t.id: t.ts for t in evidence.turns}
        segments = check_segments(data.get("segments", []), evidence.turn_ids, turn_text)
        trace.emit("check", "Structural check", segments=[r.as_dict() for r in segments],
                   removed=sum(not r.kept for r in segments))
        if self.settings.verify_claims:
            with trace.span("ground", "Grounding check") as out:
                grounding = self._ground(segments, turn_text, turn_dates)
                out.update(status=grounding.get("status"), verdicts=grounding.get("verdicts", []),
                           error=grounding.get("error"), usage=grounding.get("usage", {}),
                           removed=[{"index": r.index, "text": r.text, "reason": r.reason} for r in segments
                                    if not r.kept and r.reason and r.reason.startswith(("cited turns", "uncited"))])
        else:
            grounding = {"status": "off"}
            trace.emit("ground", "Grounding check", status="off")
        text, abstained, supported, rejected = assemble(segments, bool(data.get("abstain")))
        usage = dict(result.usage)
        for k, v in grounding.pop("usage", {}).items():
            usage[k] = usage.get(k, 0) + v
        answer = Answer(user_id=user_id, question=question, answer=text, claims=supported, abstained=abstained,
                        rejected_claims=rejected, evidence_turn_ids=sorted(evidence.turn_ids), asked_at=now,
                        usage=usage, meter=meter.summary())
        trace.emit("answer", "Answer", answer=text, abstained=abstained,
                   claims=[c.model_dump() for c in supported], removed=[c.model_dump() for c in rejected], usage=usage,
                   meter=answer.meter)
        if save:
            record = answer.model_dump()
            record.update({
                "model_answer": " ".join((seg.get("text") or "").strip() for seg in data.get("segments", [])).strip(),
                "segments": [r.as_dict() for r in segments],
                "grounding": grounding,
                "claim_support": [r.support for r in segments if r.kept and r.source == "memory"],
                "evidence_note_ids": [n.id for n in evidence.notes],
                "core_version": core.version if core else None,
                "tool_calls": tools.log,
                "notes_written": tools.written,
                "skills_offered": [k.id for k in skills],
                "history_window": {"sent": len(history), "dropped": len(full_history) - len(history)},
                "compaction": context.as_record(),
                "thread": ({**routing.as_dict(), "label": topic, "threads_in_prompt": bool(view),
                            "hidden": sorted(view.hidden) if view else [], "opened": tools.opened_threads}
                           if routing else None),
                "skills_loaded": tools.loaded_skills,
                "model": result.model,
                "created_at": now_iso(),  # wall clock, same format as every other store timestamp
                "pipeline": trace.events,
            })
            answer.id = self.store.answers.save(record)
        return answer

    def _thread_session(self, history: list[Turn], view: ThreadContext, routing: Routing, trace: Trace) -> SessionContext:
        """The session context when the chat has several threads (instead of compaction)."""
        note = (f"topic threads: {routing.as_dict()['thread']} verbatim, {len(view.hidden)} other topic(s) as one line each"
                + (f"; {view.dropped} older turns of this topic over the budget" if view.dropped else ""))
        with trace.span("session", "Session context", session_id=routing.session_id, history_turns=len(history),
                        history_tokens=_tokens(history), budget_tokens=self.settings.history_budget_tokens) as out:
            context = SessionContext(window=view.window, note=note)
            out.update(context.as_record())
            out.update(summary=None, window_turn_ids=[t.id for t in view.window], threads=view.stubs)
        return context

    def _ground(self, segments, turn_text: dict[str, str], turn_dates: dict[str, str | None]) -> dict:
        """Grounding check (one call): remove memory segments their turns do not
        support and past facts posing as general text."""
        if not checkable(segments):
            return {"status": "skipped"}
        try:
            result = self.llm.structured(
                route="ground", instructions=GROUND_INSTRUCTIONS, user_content=grounding_request(segments, turn_text, turn_dates),
                schema=GROUND_SCHEMA, effort="low", payload=segments_payload(segments, turn_text),
                model=self.settings.resolved_small_model(),  # a narrow check: the small model is enough
            )
        except LLMError as exc:
            return {"status": "error", "error": str(exc)}
        verdicts = result.data.get("segments", [])
        apply_grounding(segments, verdicts)
        return {"status": "checked", "verdicts": verdicts, "usage": result.usage}


def _with_summary(context: SessionContext, stubs: str | None = None) -> list[dict]:
    """The session as the model sees it: the compacted summary (or, with several topic
    threads, one line per other thread) first, then recent turns verbatim."""
    messages = history_messages(context.window)
    if stubs:
        if messages and messages[0]["role"] == "user" and messages[0]["content"] == "(conversation resumed)":
            messages = messages[1:]
        return [{"role": "user", "content": stubs}, {"role": "assistant", "content": "(noted)"}, *messages]
    if context.summary:
        head = [{"role": "user", "content": "[Earlier in this session, compacted. Each line cites its turns.]\n"
                                            + context.summary},
                {"role": "assistant", "content": "(noted)"}]
        if messages and messages[0]["role"] == "user" and messages[0]["content"] == "(conversation resumed)":
            messages = messages[1:]
        messages = head + messages
    return messages
