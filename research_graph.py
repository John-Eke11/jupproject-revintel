"""Research (external-market) pipeline: StateGraph nodes, Command routing, checkpointing, and the
stream_research_agent entrypoint. Nodes call into agents/research_*.py for LLM decisions and
research_tools/tavily_search.py for tool execution, translating results into Command(...) updates.

Unlike sql_graph.py, this graph never reads prior checkpointed state before a run -- initial_state
is built fresh from the research brief every call."""
import asyncio
import time
from typing import AsyncIterator, Literal, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import config
from agents.gate import resolve_gate
from agents.research_brief import build_research_brief
from agents.research_clarify import check_clarification
from agents.research_critic import critique_research
from agents.research_planner import plan_research
from agents.research_researcher import decide_research_step
from agents.research_synthesizer import (
    NO_DATA_RESPONSE,
    _clean_limitations,
    _ground_findings,
    _merge_findings,
    _result_id,
    generate_report,
    synthesize_research,
)
from data.db import advisory_lock
from data.tracing import (
    alog_research_clarification_trace,
    alog_research_partial_trace,
    alog_research_trace,
)
from errors import CLAUDE_ERRORS
from orchestrator import OrchestratorManager
from state import ResearchAgentState
from research_tools.tavily_search import execute_tool

_THREAD_ID_PREFIX = "research:"

# ── Graph Nodes ───────────────────────────────────────────────────────────────


async def planner_node(state: ResearchAgentState) -> Command[Literal["researcher"]]:
    print("[Planner] Generating research plan...")
    try:
        plan = await plan_research(state["question"])
    except CLAUDE_ERRORS as exc:
        print(f"[Planner] API error: {exc}")
        return Command(
            update={"steps": [state["question"]], "rationale": "", "revision_count": 0, "research_results": []},
            goto="researcher",
        )

    print(f"  Rationale: {plan.rationale}")
    for i, s in enumerate(plan.steps, 1):
        print(f"  {i}. {s}")
    return Command(
        update={"steps": plan.steps, "rationale": plan.rationale, "revision_count": 0, "research_results": []},
        goto="researcher",
    )


async def _run_research_step(step: str) -> dict:
    try:
        decision = await decide_research_step(step)
    except CLAUDE_ERRORS as exc:
        print(f"  [Researcher] Decision failed for step: {exc}")
        return {"step": step, "tool": None, "tool_input": {}, "result": {"error": str(exc)}}

    print(f"  -> {step[:65]}...")
    print(f"     Think: {decision.reasoning[:100]}...")
    print(f"     Tool: {decision.choice.tool}")

    tool_input = decision.choice.model_dump(exclude={"tool"})
    result_data = await execute_tool(decision.choice.tool, tool_input)
    for wr in result_data.get("results", []):
        wr["result_id"] = _result_id(wr.get("url", ""))
    return {"step": step, "tool": decision.choice.tool, "tool_input": tool_input, "result": result_data}


def _has_content(results: list[dict]) -> bool:
    return any(r.get("result", {}).get("results") or r.get("result", {}).get("text") for r in results)


async def researcher_node(state: ResearchAgentState) -> Command[Literal["synthesizer", "__end__"]]:
    """Each step's decision and tool execution are independent of every other step in the same pass
    (they target different domains, none reads another's output), so they run concurrently via
    asyncio.gather. The critic->researcher revision boundary stays sequential: revision steps are
    produced by the critic reading the prior pass's synthesis."""
    steps = state.get("steps", [])
    revision = state.get("revision_count", 0)
    label = f"revision {revision}" if revision > 0 else "initial pass"
    print(f"\n[Researcher] {len(steps)} step(s) — {label}...")

    results = list(await asyncio.gather(*(_run_research_step(step) for step in steps)))

    if not _has_content(results) and not _has_content(state.get("research_results", [])):
        print("  [Coverage Gate] No web content in any research pass — skipping synthesis.")
        return Command(update={"research_results": results, "synthesis": NO_DATA_RESPONSE}, goto=END)

    return Command(update={"research_results": results}, goto="synthesizer")


async def synthesizer_node(state: ResearchAgentState) -> Command[Literal["critic"]]:
    all_results = state["research_results"]
    print(f"\n[Synthesizer] Synthesizing {len(all_results)} total research results...")

    if not _has_content(all_results):
        print("  No web content — using no-data fallback.")
        return Command(update={"synthesis": NO_DATA_RESPONSE}, goto="critic")

    digest = ""
    for i, r in enumerate(all_results, 1):
        digest += f"\n### Step {i}: {r['step']}\n"
        digest += f"Tool: {r.get('tool', 'none')}\n"
        web_results = r.get("result", {}).get("results", [])
        if web_results:
            for wr in web_results[:4]:
                rid = wr.get("result_id", "")
                digest += f"- [{wr.get('title', '')}]({wr.get('url', '')}) [result_id: {rid}]\n"
                digest += f"  {wr.get('content', '')[:1000]}\n"
        else:
            digest += "  (No web results returned for this step)\n"

    synthesis_result = await synthesize_research(state["question"], digest)
    synthesis = synthesis_result.model_dump() if synthesis_result else None
    parse_failed = synthesis is None

    best_synthesis = state.get("best_synthesis") or {"findings": [], "limitations": []}

    if synthesis is not None:
        quality = [f for f in synthesis.get("findings", []) if f.get("confidence") in ("high", "medium")]
        print(f"  Quality findings (high/medium): {len(quality)} of {len(synthesis.get('findings', []))}")

        quality, grounding_notes = _ground_findings(quality, all_results)

        best_synthesis = _merge_findings(best_synthesis, quality)
        new_limitations = synthesis.get("limitations", []) + grounding_notes
        if new_limitations:
            best_synthesis["limitations"] = best_synthesis.get("limitations", []) + new_limitations
    else:
        print(f"  Parse failed — proceeding with existing best_synthesis ({len(best_synthesis.get('findings', []))} findings).")

    if parse_failed:
        best_synthesis["limitations"] = best_synthesis.get("limitations", []) + [
            "A synthesis pass failed to produce parseable JSON — some findings may be missing."
        ]

    print(f"  Best synthesis total findings: {len(best_synthesis.get('findings', []))}")
    return Command(update={"synthesis": synthesis or {}, "best_synthesis": best_synthesis}, goto="critic")


async def critic_node(state: ResearchAgentState) -> Command[Literal["researcher", "__end__"]]:
    print("\n[Critic] Evaluating research quality...")
    best_synthesis = state.get("best_synthesis") or {"findings": [], "limitations": []}
    findings = best_synthesis.get("findings", [])

    if not findings:
        print("  No quality findings — ending.")
        final_synthesis = {
            "findings": [],
            "gm_summary": NO_DATA_RESPONSE["gm_summary"],
            "limitations": best_synthesis.get("limitations", []) + NO_DATA_RESPONSE["limitations"],
        }
        return Command(
            update={
                "synthesis": final_synthesis,
                "critique": {"verdict": "pass", "reasoning": "No quality findings available.", "gaps": [], "additional_steps": []},
            },
            goto=END,
        )

    try:
        critique = (await critique_research(state["question"], findings)).model_dump()
    except CLAUDE_ERRORS as exc:
        print(f"[Critic] API error: {exc}")
        critique = {"verdict": "pass", "reasoning": f"API error — defaulting to pass: {exc}", "gaps": [], "additional_steps": []}

    verdict = critique["verdict"]
    revision_count = state.get("revision_count", 0)
    print(f"  Verdict: {verdict.upper()} — {critique['reasoning']}")

    if verdict == "revise" and revision_count < config.RESEARCH_MAX_REVISIONS:
        additional = critique.get("additional_steps", [])
        print(f"  Gaps: {critique.get('gaps', [])}")
        print(f"  Follow-up steps: {additional}")
        return Command(
            update={"critique": critique, "steps": additional, "revision_count": revision_count + 1},
            goto="researcher",
        )

    if revision_count >= config.RESEARCH_MAX_REVISIONS and verdict != "pass":
        # findings is guaranteed non-empty here -- the early `if not findings` return above
        # already handled that case.
        gaps = critique.get("gaps", [])
        print(f"  Max revisions ({config.RESEARCH_MAX_REVISIONS}) reached with partial findings — generating partial report.")
        gm_summary = await generate_report(state["question"], findings, gaps=gaps)
        limitations = best_synthesis.get("limitations", [])
        if gaps:
            limitations = limitations + [f"Not verified: {g}" for g in gaps]
        final_synthesis = {"findings": findings, "gm_summary": gm_summary, "limitations": limitations}
        return Command(update={"synthesis": final_synthesis, "critique": critique}, goto=END)

    print("  Generating report from best synthesis...")
    gm_summary = await generate_report(state["question"], findings)
    final_synthesis = {"findings": findings, "gm_summary": gm_summary, "limitations": best_synthesis.get("limitations", [])}
    return Command(update={"synthesis": final_synthesis, "critique": critique}, goto=END)


# ── Graph assembly ───────────────────────────────────────────────────────────

_graph = StateGraph(ResearchAgentState)
_graph.add_node("planner", planner_node)
_graph.add_node("researcher", researcher_node)
_graph.add_node("synthesizer", synthesizer_node)
_graph.add_node("critic", critic_node)
_graph.add_edge(START, "planner")
_graph.add_edge("planner", "researcher")
_graph.add_edge("researcher", "synthesizer")
_graph.add_edge("synthesizer", "critic")

_orchestrator_manager = OrchestratorManager(_graph)
get_orchestrator = _orchestrator_manager.get
close_orchestrator = _orchestrator_manager.close


# ── Trust checks ──────────────────────────────────────────────────────────────


def _compute_research_trust_checks(
    accumulated: dict,
    clarification_context: Optional[str],
    clarification,
    answer_ok: bool,
) -> dict:
    """Map the research pipeline's progress onto the 5-stage trust-check display.

    Reaching this function at all means the research gate classified the request as a genuine
    research request, so intent_classification always passes here -- gate-rejected requests are
    handled separately in stream_research_agent.
    """
    checks = {"intent_classification": "passed"}

    if clarification_context is not None or clarification is None:
        checks["clarification_gate"] = "skipped"
    else:
        checks["clarification_gate"] = "passed"

    plan_steps = accumulated.get("plan_steps")
    checks["research_planning"] = "passed" if plan_steps else "skipped"

    checks["critic_review"] = "passed" if accumulated.get("critique") else "skipped"

    checks["answer_generation"] = "passed" if answer_ok else "failed"

    return checks


# ── Streaming entrypoint ──────────────────────────────────────────────────────

# Trust-check payload for a gate short-circuit (the pipeline never ran) -- OUT_OF_SCOPE and ERROR
# each get their own distinct shape; every other category (INTERNAL/CONVERSATIONAL) shares the default.
_GATE_SHORT_CIRCUIT_CHECKS = {
    "OUT_OF_SCOPE": {
        "intent_classification": "failed",
        "clarification_gate": "skipped",
        "research_planning": "skipped",
        "critic_review": "skipped",
        "answer_generation": "passed",
    },
    "ERROR": {
        "intent_classification": "failed",
        "clarification_gate": "skipped",
        "research_planning": "skipped",
        "critic_review": "skipped",
        "answer_generation": "skipped",
    },
}
_GATE_SHORT_CIRCUIT_CHECKS_DEFAULT = {
    "intent_classification": "passed",
    "clarification_gate": "skipped",
    "research_planning": "skipped",
    "critic_review": "skipped",
    "answer_generation": "passed",
}


async def stream_research_agent(
    question: str,
    thread_id: str,
    clarification_context: Optional[str] = None,
) -> AsyncIterator[dict]:
    """
    question:              the user's current message (the original ask, or -- when continuing
                           after a clarification round -- the user's answer to the clarifying
                           questions).
    clarification_context: when the caller knows this turn is answering a prior clarification
                           request, pass the ORIGINAL question here so it is preserved alongside
                           the clarification response rather than one overwriting the other in
                           the trace.
    """
    start_time = time.time()

    # ── Research gate ─────────────────────────────────────────────────────────
    gate_result = await resolve_gate(question, mode="research", wrong_mode_label="INTERNAL")
    if gate_result is not None:
        category, gate_response = gate_result
        print(f"  [research gate] Returning direct response ({category}) — skipping pipeline")

        checks = _GATE_SHORT_CIRCUIT_CHECKS.get(category, _GATE_SHORT_CIRCUIT_CHECKS_DEFAULT)
        yield {"event_type": "trust_checks", "payload": {"checks": checks}}
        yield {"event_type": "answer", "payload": {"answer": gate_response}}
        return

    # ── Clarification gate ────────────────────────────────────────────────────
    clarification = None if clarification_context else await check_clarification(question)
    if clarification and clarification.needs_clarification and clarification.questions:
        latency_ms = int((time.time() - start_time) * 1000)
        await alog_research_clarification_trace(question, thread_id, latency_ms, clarification.model_dump())
        yield {
            "event_type": "trust_checks",
            "payload": {
                "checks": {
                    "intent_classification": "passed",
                    "clarification_gate": "passed",
                    "research_planning": "skipped",
                    "critic_review": "skipped",
                    "answer_generation": "passed",
                }
            },
        }
        yield {
            "event_type": "clarify",
            "payload": {"message": clarification.message, "questions": clarification.questions},
        }
        return

    # Verification deliberately omitted -- restating the question adds no value.

    # ── Research brief transformation ─────────────────────────────────────────
    research_brief = await build_research_brief(question, clarification_context)

    # checkpoint_ns is reserved for LangGraph subgraph nesting -- thread_id is prefixed instead.
    thread_config = {"configurable": {"thread_id": _THREAD_ID_PREFIX + thread_id}}

    initial_state: ResearchAgentState = {
        "question": research_brief,
        "steps": [],
        "rationale": "",
        "research_results": [],
        "synthesis": {},
        "critique": {},
        "revision_count": 0,
        "best_synthesis": {"findings": [], "limitations": []},
    }

    accumulated: dict = {"research_results": [], "research_brief": research_brief}

    try:
        orchestrator = await get_orchestrator()
        async with advisory_lock("research_turn_lock", thread_id):
            async for update in orchestrator.astream(initial_state, config=thread_config, stream_mode="updates"):
                node_name, node_output = next(iter(update.items()))

                if node_output is None:
                    continue

                if "research_results" in node_output:
                    accumulated["research_results"] = (
                        accumulated.get("research_results", []) + node_output["research_results"]
                    )
                    rest = {k: v for k, v in node_output.items() if k != "research_results"}
                    accumulated.update(rest)
                else:
                    accumulated.update(node_output)

                if node_name == "planner":
                    steps = node_output.get("steps", [])
                    accumulated["plan_steps"] = steps
                    accumulated["plan_rationale"] = node_output.get("rationale", "")
                    yield {
                        "event_type": "plan",
                        "payload": {"rationale": node_output.get("rationale", ""), "steps": steps},
                    }
                    yield {"event_type": "status", "payload": {"message": f"Researching {len(steps)} steps..."}}

                elif node_name == "synthesizer":
                    yield {"event_type": "critic", "payload": {"verdict": "reviewing"}}

                elif node_name == "critic":
                    critique = node_output.get("critique", {})
                    verdict = critique.get("verdict", "pass")

                    is_actual_revise = "revision_count" in node_output and verdict == "revise"

                    if is_actual_revise:
                        additional_steps = critique.get("additional_steps", [])
                        yield {
                            "event_type": "critic",
                            "payload": {
                                "verdict": "revise",
                                "reasoning": critique.get("reasoning", ""),
                                "additional_steps": additional_steps,
                            },
                        }
                        yield {
                            "event_type": "status",
                            "payload": {"message": f"Researching {len(additional_steps)} follow-up steps..."},
                        }
                    else:
                        yield {
                            "event_type": "critic",
                            "payload": {"verdict": "pass", "reasoning": critique.get("reasoning", "")},
                        }

            total_latency_ms = int((time.time() - start_time) * 1000)

            final_synthesis = accumulated.get("synthesis", {})
            best_synthesis = accumulated.get("best_synthesis", {"findings": [], "limitations": []})
            findings = best_synthesis.get("findings", [])
            gm_summary = final_synthesis.get("gm_summary", "")
            limitations = final_synthesis.get("limitations") or best_synthesis.get("limitations", [])

            yield {
                "event_type": "trust_checks",
                "payload": {
                    "checks": _compute_research_trust_checks(
                        accumulated, clarification_context, clarification, answer_ok=bool(gm_summary)
                    )
                },
            }

            yield {
                "event_type": "answer",
                "payload": {
                    "answer": gm_summary,
                    "sources": [
                        {
                            "claim": f.get("claim", ""),
                            "source": f.get("source", ""),
                            "relevance": f.get("relevance", ""),
                            "confidence": f.get("confidence", "low"),
                        }
                        for f in findings
                    ],
                    "caveats": _clean_limitations(limitations),
                },
            }

            await alog_research_trace(
                accumulated, total_latency_ms, thread_id, question, clarification_context=clarification_context,
            )

    except Exception as exc:
        total_latency_ms = int((time.time() - start_time) * 1000)
        await alog_research_partial_trace(
            question, thread_id, total_latency_ms, str(exc),
            clarification_context=clarification_context, research_brief=accumulated.get("research_brief"),
        )
        yield {
            "event_type": "trust_checks",
            "payload": {
                "checks": _compute_research_trust_checks(
                    accumulated, clarification_context, clarification, answer_ok=False
                )
            },
        }
        yield {"event_type": "error", "payload": {"message": "Something went wrong. Please try again in a moment."}}
