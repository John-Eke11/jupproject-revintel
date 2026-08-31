"""Trace-table writes for both pipelines: query_traces (SQL) and research_traces (research), each
as a sync writer plus an async wrapper."""
import asyncio
import json
from typing import Callable, Optional

from data.db import get_connection


def _write_trace(insert_sql: str, build_params: Callable[[], tuple], ok_message: str, warn_label: str) -> None:
    """Executes insert_sql with build_params()'s result, logging success or failure. Never raises."""
    try:
        params = build_params()
        conn = get_connection()
        with conn.cursor() as cur:
            cur.execute(insert_sql, params)
        conn.commit()
        conn.close()
        print(f"  [trace] {ok_message}")
    except Exception as exc:
        print(f"  [trace] WARNING: {warn_label} failed: {exc}")


# ---------------------------------------------------------------------------
# SQL pipeline -- public.query_traces
# ---------------------------------------------------------------------------


def log_sql_trace(state: dict, latency_ms: int, thread_id: str, question: str) -> None:
    _write_trace(
        """
        INSERT INTO query_traces (
            thread_id, question,
            generated_sql, sql_intent, is_direct_answer,
            sql_validation_passed, sql_validation_errors,
            rows_returned, db_error,
            retry_count, result_retry_count, error_type,
            result_validation_passed, result_validation_warnings,
            final_answer, total_latency_ms
        ) VALUES (
            %s, %s,
            %s, %s, %s,
            %s, %s::jsonb,
            %s, %s,
            %s, %s, %s,
            %s, %s::jsonb,
            %s, %s
        )
        """,
        lambda: (
            thread_id,
            question,
            state.get("generated_sql"),
            state.get("sql_intent"),
            state.get("is_direct_answer", False),
            state.get("sql_validation_passed"),
            json.dumps(state.get("sql_validation_errors") or []),
            state.get("rows_returned"),
            state.get("db_error"),
            state.get("retry_count", 0),
            state.get("result_retry_count", 0),
            state.get("error_type"),
            state.get("result_validation_passed"),
            json.dumps(state.get("result_validation_warnings") or []),
            state.get("final_answer"),
            latency_ms,
        ),
        f"Written -- latency={latency_ms}ms  thread={thread_id}",
        "trace write",
    )


def log_sql_partial_trace(question: str, thread_id: str, latency_ms: int, error_message: str) -> None:
    _write_trace(
        """
        INSERT INTO query_traces (
            thread_id, question,
            is_direct_answer, db_error, error_type,
            retry_count, result_retry_count,
            total_latency_ms
        ) VALUES (
            %s, %s,
            %s, %s, %s,
            %s, %s,
            %s
        )
        """,
        lambda: (
            thread_id,
            question,
            False,
            error_message,
            "unhandled_exception",
            0,
            0,
            latency_ms,
        ),
        f"Partial trace written -- latency={latency_ms}ms  thread={thread_id}",
        "partial trace write",
    )


async def alog_sql_trace(state: dict, latency_ms: int, thread_id: str, question: str) -> None:
    await asyncio.to_thread(log_sql_trace, state, latency_ms, thread_id, question)


async def alog_sql_partial_trace(question: str, thread_id: str, latency_ms: int, error_message: str) -> None:
    await asyncio.to_thread(log_sql_partial_trace, question, thread_id, latency_ms, error_message)


# ---------------------------------------------------------------------------
# Research pipeline -- public.research_traces
# ---------------------------------------------------------------------------


def log_research_trace(
    accumulated: dict,
    latency_ms: int,
    thread_id: str,
    question: str,
    error_type: Optional[str] = None,
    clarification_context: Optional[str] = None,
) -> None:
    def _params() -> tuple:
        best_synthesis = accumulated.get("best_synthesis", {"findings": [], "limitations": []})
        synthesis = accumulated.get("synthesis", {})
        critique = accumulated.get("critique", {})
        research_results = accumulated.get("research_results", [])
        tool_calls = [r["tool"] for r in research_results if r.get("tool")]
        return (
            thread_id,
            question,
            clarification_context,
            accumulated.get("research_brief"),
            json.dumps(accumulated.get("plan_steps", [])),
            accumulated.get("plan_rationale"),
            accumulated.get("revision_count", 0),
            len(best_synthesis.get("findings", [])),
            json.dumps(tool_calls),
            critique.get("verdict") or error_type,
            synthesis.get("gm_summary", ""),
            latency_ms,
            error_type,
        )

    _write_trace(
        """
        INSERT INTO research_traces (
            thread_id, question, clarification_context,
            research_brief, plan_steps, plan_rationale,
            revision_count, findings_count,
            tool_calls, final_verdict,
            gm_summary, total_latency_ms,
            error_type
        ) VALUES (
            %s, %s, %s,
            %s, %s::jsonb, %s,
            %s, %s,
            %s::jsonb, %s,
            %s, %s,
            %s
        )
        """,
        _params,
        f"Written -- latency={latency_ms}ms  thread={thread_id}",
        "research trace write",
    )


def log_research_partial_trace(
    question: str,
    thread_id: str,
    latency_ms: int,
    error_message: str,
    clarification_context: Optional[str] = None,
    research_brief: Optional[str] = None,
) -> None:
    _write_trace(
        """
        INSERT INTO research_traces (
            thread_id, question, clarification_context,
            research_brief,
            revision_count, findings_count,
            tool_calls, final_verdict,
            gm_summary, total_latency_ms,
            error_type
        ) VALUES (
            %s, %s, %s,
            %s,
            %s, %s,
            %s::jsonb, %s,
            %s, %s,
            %s
        )
        """,
        lambda: (
            thread_id,
            question,
            clarification_context,
            research_brief,
            0,
            0,
            json.dumps([]),
            "unhandled_exception",
            error_message[:500],
            latency_ms,
            "unhandled_exception",
        ),
        f"Partial research trace written -- latency={latency_ms}ms  thread={thread_id}",
        "partial research trace write",
    )


def log_research_clarification_trace(
    question: str, thread_id: str, latency_ms: int, clarification: dict
) -> None:
    """Logs the turn where the clarification gate asked follow-up questions instead of running the
    research graph."""
    def _params() -> tuple:
        message = clarification.get("message", "")
        questions = clarification.get("questions", [])
        summary = (message + "\n" + "\n".join(f"- {q}" for q in questions)).strip()
        return (
            thread_id,
            question,
            0,
            0,
            json.dumps([]),
            "clarification_requested",
            summary,
            latency_ms,
            None,
        )

    _write_trace(
        """
        INSERT INTO research_traces (
            thread_id, question,
            revision_count, findings_count,
            tool_calls, final_verdict,
            gm_summary, total_latency_ms,
            error_type
        ) VALUES (
            %s, %s,
            %s, %s,
            %s::jsonb, %s,
            %s, %s,
            %s
        )
        """,
        _params,
        f"Clarification trace written -- latency={latency_ms}ms  thread={thread_id}",
        "clarification trace write",
    )


async def alog_research_trace(
    accumulated: dict,
    latency_ms: int,
    thread_id: str,
    question: str,
    error_type: Optional[str] = None,
    clarification_context: Optional[str] = None,
) -> None:
    await asyncio.to_thread(
        log_research_trace, accumulated, latency_ms, thread_id, question, error_type, clarification_context,
    )


async def alog_research_partial_trace(
    question: str,
    thread_id: str,
    latency_ms: int,
    error_message: str,
    clarification_context: Optional[str] = None,
    research_brief: Optional[str] = None,
) -> None:
    await asyncio.to_thread(
        log_research_partial_trace, question, thread_id, latency_ms, error_message,
        clarification_context, research_brief,
    )


async def alog_research_clarification_trace(
    question: str, thread_id: str, latency_ms: int, clarification: dict
) -> None:
    await asyncio.to_thread(log_research_clarification_trace, question, thread_id, latency_ms, clarification)
