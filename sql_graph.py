"""SQL (internal-data) pipeline: StateGraph nodes, Command routing, checkpointing, and the
stream_run_agent entrypoint. Nodes call into agents/sql_router.py, agents/sql_answer.py,
agents/gate.py, and sql/validation.py for decisions, and translate the results into Command(...)
updates."""
import asyncio
import json
import time
from typing import AsyncIterator, Literal, Optional

import psycopg2
import psycopg2.extras
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import config
from agents.gate import resolve_gate
from agents.sql_answer import generate_answer as generate_sql_answer
from agents.sql_router import decide_sql, fix_sql
from data.db import advisory_lock, get_connection
from data.tracing import alog_sql_partial_trace, alog_sql_trace
from errors import API_ERRORS, CLAUDE_ERRORS, CONTEXT_LENGTH_ERROR_MESSAGE, error_message_for, is_context_length_error
from orchestrator import OrchestratorManager
from sql.validation import validate_results, validate_sql_safety
from state import SQLAgentState

_THREAD_ID_PREFIX = "sql:"

CONNECTION_ERROR_MESSAGE = (
    "Something went wrong accessing the data. Please try again in a moment."
)
REFUSAL_MESSAGE = (
    "That request is outside Jupiter's scope. "
    "Ask about hotel revenue data or Lisbon market intelligence."
)
TIMEOUT_ERROR_MESSAGE = (
    "That question took too long to answer. Try asking about a shorter time period — "
    "for example, a single month rather than the full year."
)

# API_ERRORS (a subset of CLAUDE_ERRORS) is caught before CLAUDE_ERRORS in route_node/fix_sql_node,
# distinguishing an API failure (errors.error_message_for) from a refusal/parse failure (REFUSAL_MESSAGE).

# ── Helpers ───────────────────────────────────────────────────────────────────


def _strip_fences(sql: str) -> str:
    sql = sql.strip()
    if sql.startswith("```"):
        lines = sql.splitlines()
        inner = lines[1:]
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        sql = "\n".join(inner).strip()
    return sql


def _normalize_sql(sql: str) -> str:
    return sql.replace("≥", ">=").replace("≤", "<=").replace("≠", "!=").replace("–", "-")


def execute_sql(query: str) -> tuple[list[dict], Optional[str], Optional[str]]:
    conn = None
    try:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SET statement_timeout = '10s'")
        except Exception as exc:
            print(f"  [execute_sql] WARNING: could not set statement_timeout: {exc}")
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(query)
            rows = [dict(row) for row in cur.fetchall()]
        return rows, None, None
    except psycopg2.errors.QueryCanceled as exc:
        print(f"  [execute_sql] Timeout: {exc}")
        return [], str(exc), "timeout_error"
    except psycopg2.OperationalError as exc:
        print(f"  [execute_sql] Connection error: {exc}")
        return [], str(exc), "connection_error"
    except Exception as exc:
        print(f"  [execute_sql] SQL error: {exc}")
        return [], str(exc), "sql_error"
    finally:
        # Every prior return path only closed on success -- a failing query (timeout, bad SQL,
        # dropped connection) leaked the connection. execute_sql_node retries through fix_sql up to
        # SQL_MAX_RETRIES+1 times per turn, so repeated bad queries under concurrent users could
        # exhaust Postgres's max_connections. finally guarantees exactly one close on every exit path.
        if conn is not None:
            conn.close()


def _first_user_question(state: SQLAgentState) -> str:
    """Returns the first HumanMessage's content -- later user messages may be internal retry
    diagnostics, not the original question."""
    return next((m.content for m in state["messages"] if isinstance(m, HumanMessage)), "")


# ── Graph Nodes ───────────────────────────────────────────────────────────────


async def route_node(state: SQLAgentState) -> Command[Literal["validate_sql", "generate_answer"]]:
    try:
        decision = await decide_sql(state["messages"])
    except API_ERRORS as exc:
        print(f"  [route] API error: {exc}")
        return Command(
            update={"error_type": "api_error", "final_answer": error_message_for(exc), "is_direct_answer": True},
            goto="generate_answer",
        )
    except CLAUDE_ERRORS as exc:
        # Structured-output coercion failure: refusal, empty, or malformed response.
        print(f"  [route] Refusal/parse failure: {exc}")
        return Command(
            update={"final_answer": REFUSAL_MESSAGE, "is_direct_answer": True},
            goto="generate_answer",
        )

    if decision.action == "run_query":
        sql = _normalize_sql(_strip_fences(decision.query or ""))
        intent = decision.intent or ""
        print(f"  [route] -> validate_sql | intent: {intent}")
        return Command(
            update={"generated_sql": sql, "sql_intent": intent, "is_direct_answer": False},
            goto="validate_sql",
        )

    print("  [route] -> generate_answer (direct)")
    return Command(
        update={"final_answer": decision.direct_answer or "", "is_direct_answer": True},
        goto="generate_answer",
    )


def validate_sql_node(state: SQLAgentState) -> Command[Literal["execute_sql", "generate_answer"]]:
    sql = state.get("generated_sql")

    if not sql:
        print("  [validate] WARNING: no SQL in state -> generate_answer")
        return Command(
            update={
                "sql_validation_passed": False,
                "sql_validation_errors": ["EMPTY_SQL: no query was generated"],
                "final_answer": "I wasn't able to process that request. Please try rephrasing your question.",
                "is_direct_answer": True,
            },
            goto="generate_answer",
        )

    passed, errors = validate_sql_safety(sql)

    if passed:
        print("  [validate] PASS -> execute_sql")
        return Command(
            update={"sql_validation_passed": True, "sql_validation_errors": []},
            goto="execute_sql",
        )

    print(f"  [validate] FAIL ({len(errors)} violation(s)) -> generate_answer")
    for e in errors:
        print(f"    • {e}")
    return Command(
        update={
            "sql_validation_passed": False,
            "sql_validation_errors": errors,
            "final_answer": "I wasn't able to process that request. Please try rephrasing your question.",
            "is_direct_answer": True,
        },
        goto="generate_answer",
    )


async def execute_sql_node(
    state: SQLAgentState,
) -> Command[Literal["fix_sql", "validate_results", "generate_answer"]]:
    print(f"  [execute] Running SQL (attempt {state['retry_count'] + 1})...")
    rows, error, error_type = await asyncio.to_thread(execute_sql, state["generated_sql"])

    if error_type == "connection_error":
        print("  [execute] Connection error -> generate_answer directly")
        return Command(
            update={
                "error_type": "connection_error",
                "final_answer": CONNECTION_ERROR_MESSAGE,
                "is_direct_answer": True,
            },
            goto="generate_answer",
        )

    if error_type == "timeout_error":
        print(f"  [execute] Timeout (attempt {state['retry_count'] + 1})")
        if state["retry_count"] < config.SQL_MAX_RETRIES:
            diagnostic = (
                "The previous query exceeded the time limit and was cancelled. "
                "Rewrite it to be simpler and more targeted, for example remove unnecessary joins if possible. "
                "Call run_sql_query with the revised query."
            )
            return Command(
                update={
                    "error_type": "timeout_error",
                    "retry_count": state["retry_count"] + 1,
                    "messages": [HumanMessage(content=diagnostic)],
                },
                goto="fix_sql",
            )
        print("  [execute] Max retries reached (timeout) -> generate_answer")
        return Command(
            update={
                "error_type": "timeout_error",
                "final_answer": TIMEOUT_ERROR_MESSAGE,
                "is_direct_answer": True,
            },
            goto="generate_answer",
        )

    if error_type == "sql_error":
        print(f"  [execute] SQL error: {error}")
        if state["retry_count"] < config.SQL_MAX_RETRIES:
            return Command(
                update={"error_type": "sql_error", "db_error": error, "sql_results": None},
                goto="fix_sql",
            )
        print("  [execute] Max retries reached (sql_error) -> generate_answer")
        return Command(
            update={"error_type": "sql_error", "db_error": error, "sql_results": None},
            goto="generate_answer",
        )

    print(f"  [execute] OK — {len(rows)} rows returned -> validate_results")
    return Command(
        update={"sql_results": rows, "db_error": None, "error_type": None, "rows_returned": len(rows)},
        goto="validate_results",
    )


async def fix_sql_node(state: SQLAgentState) -> Command[Literal["validate_sql", "generate_answer"]]:
    if state.get("db_error"):
        fix_prompt = (
            f"The SQL query below failed with this database error:\n\n"
            f"Error: {state['db_error']}\n\n"
            f"Failed SQL:\n{state['generated_sql']}\n\n"
            f"Fix the SQL so it runs without errors. "
            f"Call run_sql_query with the corrected query."
        )
        fix_messages = state["messages"] + [HumanMessage(content=fix_prompt)]
    else:
        fix_messages = state["messages"]

    try:
        decision = await fix_sql(fix_messages)
    except API_ERRORS as exc:
        print(f"  [fix] API error: {exc}")
        return Command(
            update={"error_type": "api_error", "final_answer": error_message_for(exc), "is_direct_answer": True},
            goto="generate_answer",
        )
    except CLAUDE_ERRORS as exc:
        print(f"  [fix] Refusal/parse failure: {exc}")
        return Command(
            update={"final_answer": REFUSAL_MESSAGE, "is_direct_answer": True},
            goto="generate_answer",
        )

    fixed_sql = _normalize_sql(_strip_fences(decision.query))
    update = {"generated_sql": fixed_sql, "sql_intent": decision.intent, "db_error": None}
    if state.get("db_error"):
        update["retry_count"] = state["retry_count"] + 1
        print(f"  [fix] Fixed SQL ready (DB retry {update['retry_count']}) -> validate_sql")
    else:
        print(f"  [fix] Fixed SQL ready (result retry {state['result_retry_count']}) -> validate_sql")
    return Command(update=update, goto="validate_sql")


def validate_results_node(state: SQLAgentState) -> Command[Literal["generate_answer", "fix_sql"]]:
    rows = state.get("sql_results") or []
    passed, warnings = validate_results(rows)

    if passed:
        print("  [result_validate] PASS -> generate_answer")
        return Command(
            update={"result_validation_passed": True, "result_validation_warnings": []},
            goto="generate_answer",
        )

    if not rows:
        print("  [result_validate] FAIL (empty result) -> generate_answer")
        return Command(
            update={
                "result_validation_passed": False,
                "result_validation_warnings": warnings,
                "final_answer": (
                    "Query returned no results — likely a period or filter with no matching data. "
                    "Try a specific date range, e.g. 'ADR in Q1 2025'."
                ),
                "is_direct_answer": True,
            },
            goto="generate_answer",
        )

    print(f"  [result_validate] FAIL ({len(warnings)} violation(s))")
    for w in warnings:
        print(f"    • {w}")

    if state["result_retry_count"] < config.SQL_MAX_RESULT_RETRIES:
        diagnostic = (
            "Result validation failed. Specific violations:\n"
            + "\n".join(f"- {w}" for w in warnings)
            + "\n\nRegenerate the SQL fixing these specific issues. "
            "Call run_sql_query with the corrected query."
        )
        new_result_retry = state["result_retry_count"] + 1
        print(f"  [result_validate] Routing to fix_sql (result retry {new_result_retry})")
        return Command(
            update={
                "result_validation_passed": False,
                "result_validation_warnings": warnings,
                "result_retry_count": new_result_retry,
                "messages": [HumanMessage(content=diagnostic)],
            },
            goto="fix_sql",
        )

    print("  [result_validate] Max result retries reached -> generate_answer")
    return Command(
        update={
            "result_validation_passed": False,
            "result_validation_warnings": warnings,
            "final_answer": (
                "Unable to return a validated result for that query. Try rephrasing or narrowing the scope."
            ),
            "is_direct_answer": True,
        },
        goto="generate_answer",
    )


async def generate_answer_node(state: SQLAgentState) -> Command[Literal["__end__"]]:
    if state["is_direct_answer"]:
        print("  [answer] Direct answer -> END")
        return Command(update={}, goto=END)

    if state["db_error"]:
        print("  [answer] Surfacing DB error -> END")
        return Command(
            update={
                "final_answer": json.dumps({
                    "direct_answer": "I was unable to retrieve the data needed for your question. Please try again later.",
                    "error": state["db_error"],
                    "sql_query": state["generated_sql"],
                })
            },
            goto=END,
        )

    results = state["sql_results"] or []
    question = _first_user_question(state)

    try:
        answer = await generate_sql_answer(question, state["generated_sql"], results)
        print("  [answer] Structured answer generated -> END")
        return Command(update={"final_answer": json.dumps(answer.model_dump())}, goto=END)
    except CLAUDE_ERRORS as exc:
        print(f"  [answer] API error: {exc}")
        message = (
            CONTEXT_LENGTH_ERROR_MESSAGE if is_context_length_error(exc)
            else "I was unable to generate a response at this time. Please try your question again in a moment."
        )
        return Command(
            update={"error_type": "api_error", "final_answer": message},
            goto=END,
        )


# ── Graph assembly ───────────────────────────────────────────────────────────

_graph = StateGraph(SQLAgentState)
_graph.add_node("route", route_node)
_graph.add_node("validate_sql", validate_sql_node)
_graph.add_node("execute_sql", execute_sql_node)
_graph.add_node("validate_results", validate_results_node)
_graph.add_node("fix_sql", fix_sql_node)
_graph.add_node("generate_answer", generate_answer_node)
_graph.add_edge(START, "route")

_orchestrator_manager = OrchestratorManager(_graph)
get_orchestrator = _orchestrator_manager.get
close_orchestrator = _orchestrator_manager.close


# ── Trust checks ──────────────────────────────────────────────────────────────


def _compute_trust_checks(state: dict) -> dict:
    """Map the final graph state onto the 5-stage trust-check display.

    Each stage is one of "passed", "failed", or "skipped" (never reached because
    an earlier stage halted the pipeline or made the stage inapplicable).
    """
    is_direct = state.get("is_direct_answer", False)
    error_type = state.get("error_type")
    generated_sql = state.get("generated_sql")
    db_error = state.get("db_error")
    sql_validation_passed = state.get("sql_validation_passed")
    result_validation_passed = state.get("result_validation_passed")

    # Reaching generate_answer at all means the gate + route classified the request
    # as an internal data question.
    checks = {"intent_classification": "passed"}

    # Safety gate: only ran if validate_sql_node executed (it sets this explicitly,
    # even when the query was empty — distinct from the "never ran" None default).
    if sql_validation_passed is None:
        checks["safety_gate"] = "skipped"
    elif sql_validation_passed is False:
        checks["safety_gate"] = "failed"
    else:
        checks["safety_gate"] = "passed"

    # Query execution: only ran if the safety gate passed. db_error covers
    # sql_error after retries are exhausted; connection_error and timeout_error
    # (after retries) short-circuit straight to generate_answer without setting
    # db_error, so they must be checked via error_type too.
    if checks["safety_gate"] != "passed":
        checks["query_execution"] = "skipped"
    elif db_error or error_type in ("sql_error", "timeout_error", "connection_error"):
        checks["query_execution"] = "failed"
    else:
        checks["query_execution"] = "passed"

    # Result validation: only ran if the query executed successfully.
    if checks["query_execution"] != "passed":
        checks["result_validation"] = "skipped"
    elif result_validation_passed is False:
        checks["result_validation"] = "failed"
    elif result_validation_passed is True:
        checks["result_validation"] = "passed"
    else:
        checks["result_validation"] = "skipped"

    # Answer generation: failed if we're surfacing an error to the user.
    if is_direct and (error_type is not None or generated_sql is not None):
        checks["answer_generation"] = "failed"
    elif (db_error or error_type) and not is_direct:
        checks["answer_generation"] = "failed"
    else:
        checks["answer_generation"] = "passed"

    return checks


# ── Streaming entrypoint ──────────────────────────────────────────────────────

# Trust-check payload for a gate short-circuit (the graph never ran) -- OUT_OF_SCOPE and ERROR each
# get their own distinct shape; every other category (RESEARCH/CONVERSATIONAL) shares the default.
_GATE_SHORT_CIRCUIT_CHECKS = {
    "OUT_OF_SCOPE": {
        "intent_classification": "passed",
        "safety_gate": "failed",
        "query_execution": "skipped",
        "result_validation": "skipped",
        "answer_generation": "passed",
    },
    "ERROR": {
        "intent_classification": "failed",
        "safety_gate": "skipped",
        "query_execution": "skipped",
        "result_validation": "skipped",
        "answer_generation": "skipped",
    },
}
_GATE_SHORT_CIRCUIT_CHECKS_DEFAULT = {
    "intent_classification": "passed",
    "safety_gate": "skipped",
    "query_execution": "skipped",
    "result_validation": "skipped",
    "answer_generation": "passed",
}


async def stream_run_agent(question: str, thread_id: str) -> AsyncIterator[dict]:
    """Never raises -- every failure path yields an "error" SSE event and (where a partial trace
    makes sense) logs it."""
    start_time = time.time()

    # ── SQL gate ──────────────────────────────────────────────────────────────
    gate_result = await resolve_gate(question, mode="sql", wrong_mode_label="RESEARCH")
    if gate_result is not None:
        category, gate_response = gate_result
        print(f"  [sql gate] Returning direct response ({category}) — skipping graph")

        checks = _GATE_SHORT_CIRCUIT_CHECKS.get(category, _GATE_SHORT_CIRCUIT_CHECKS_DEFAULT)
        yield {"event_type": "trust_checks", "payload": {"checks": checks}}
        yield {"event_type": "answer", "payload": {"answer": gate_response}}
        return

    try:
        orchestrator = await get_orchestrator()
        # checkpoint_ns is reserved for LangGraph subgraph nesting -- thread_id is prefixed instead
        # to isolate this graph's checkpoints from research_graph.py's and other consumers of this
        # Postgres database.
        thread_config = {"configurable": {"thread_id": _THREAD_ID_PREFIX + thread_id}}

        async with advisory_lock("sql_turn_lock", thread_id):
            prior = await orchestrator.aget_state(thread_config)

            new_messages: list = []
            if prior.values and prior.values.get("final_answer"):
                new_messages.append(AIMessage(content=prior.values["final_answer"]))
            new_messages.append(HumanMessage(content=question))

            initial_state: SQLAgentState = {
                "messages": new_messages,
                "generated_sql": None,
                "sql_intent": None,
                "sql_results": None,
                "db_error": None,
                "retry_count": 0,
                "final_answer": None,
                "is_direct_answer": False,
                "sql_validation_passed": None,
                "sql_validation_errors": [],
                "result_validation_passed": None,
                "result_validation_warnings": [],
                "result_retry_count": 0,
                "error_type": None,
                "rows_returned": None,
            }

            accumulated: dict = {}

            async for update in orchestrator.astream(initial_state, config=thread_config, stream_mode="updates"):
                node_name, node_output = next(iter(update.items()))
                # LangGraph streams an empty Command(update={}) as None -- guard against it.
                if node_output:
                    accumulated.update(node_output)

                if node_name == "route":
                    if node_output.get("sql_intent") and not node_output.get("is_direct_answer"):
                        yield {"event_type": "intent", "payload": {"intent": node_output["sql_intent"]}}
                        yield {"event_type": "status", "payload": {"message": "Running analysis..."}}

                elif node_name == "validate_sql":
                    if node_output and node_output.get("sql_validation_passed") is False:
                        errors = node_output.get("sql_validation_errors", [])
                        yield {
                            "event_type": "safety_blocked",
                            "payload": {
                                "reason": errors[0] if errors else "Query blocked by safety gate.",
                                "violations": errors,
                            },
                        }

                elif node_name == "validate_results":
                    if node_output.get("result_validation_passed"):
                        yield {"event_type": "status", "payload": {"message": "Preparing your answer..."}}

                elif node_name == "generate_answer":
                    is_direct = accumulated.get("is_direct_answer", False)
                    error_type = accumulated.get("error_type")
                    generated_sql = accumulated.get("generated_sql")
                    db_error = accumulated.get("db_error")
                    final_answer = accumulated.get("final_answer", "")

                    yield {"event_type": "trust_checks", "payload": {"checks": _compute_trust_checks(accumulated)}}

                    if is_direct and generated_sql is None and error_type is None:
                        # True direct answer from route_node (definition, explanation)
                        yield {"event_type": "answer", "payload": {"answer": final_answer}}

                    elif is_direct:
                        # Failure: validation error, retry exhaustion, connection/API error
                        yield {"event_type": "error", "payload": {"message": final_answer}}

                    elif db_error or error_type:
                        # DB error path, or a CLAUDE_ERRORS failure inside generate_answer_node
                        # (final_answer is plain text here, not JSON).
                        try:
                            parsed = json.loads(final_answer)
                            message = parsed.get("direct_answer", final_answer)
                        except (json.JSONDecodeError, TypeError):
                            message = final_answer or "I was unable to retrieve the data. Please try again."
                        yield {"event_type": "error", "payload": {"message": message}}

                    else:
                        # SQL path succeeded -- final_answer is well-formed JSON here.
                        parsed = json.loads(final_answer)
                        payload: dict = {
                            "answer": parsed.get("direct_answer", ""),
                            "sql_query": accumulated.get("generated_sql", ""),
                            "rows_returned": accumulated.get("rows_returned", 0),
                            "caveats": ["Based on Hotel Lisboa Central synthetic dataset"] + parsed.get("caveats", []),
                        }
                        if parsed.get("analysis"):
                            payload["analysis"] = parsed["analysis"]
                        if parsed.get("data"):
                            payload["data"] = parsed["data"][:25]
                        yield {"event_type": "answer", "payload": payload}

            total_latency_ms = int((time.time() - start_time) * 1000)
            await alog_sql_trace(accumulated, total_latency_ms, thread_id, question)

    except Exception as exc:
        total_latency_ms = int((time.time() - start_time) * 1000)
        await alog_sql_partial_trace(question, thread_id, total_latency_ms, str(exc))
        yield {"event_type": "error", "payload": {"message": CONNECTION_ERROR_MESSAGE}}
