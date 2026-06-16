import json
from typing import Optional

import psycopg2
import psycopg2.extras
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import DATABASE_URL
from agents.sql_agent import stream_run_agent
from agents.research_agent import stream_research_agent

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    thread_id: str
    # Set by the frontend when this message is the user's answer to a prior
    # `clarify` event — should contain the ORIGINAL question that triggered the
    # clarification round, so it's preserved in the trace alongside the answer
    # rather than being overwritten by it.
    clarification_context: Optional[str] = None
    # When True the request is routed to the research agent (frontend research
    # toggle). When False (default) it goes to the SQL agent.
    force_research: Optional[bool] = False


def _sse(event_type: str, payload: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


def _parse_clarification(question: str, clarification_context: Optional[str]):
    """Parse the frontend's clarification payload into (question, clarification_context).

    The frontend now sends a structured string in the format:

        Question: <original question>

        Context:
        Q: <clarifying question 1>
        A: <user answer 1>

        Q: <clarifying question 2>
        A: <user answer 2>
        ...

    We split on the "Context:" separator:
      - question              → the original question (after "Question:")
      - clarification_context → the full Q&A block (after "Context:")

    Legacy format (old single-line concatenation) is also handled as a fallback.
    If clarification_context is already provided by the caller, pass through untouched.
    """
    if clarification_context:
        return question, clarification_context

    # ── New structured format: "Question: ...\n\nContext:\nQ: ...\nA: ..." ──
    if question.startswith("Question:") and "\nContext:" in question:
        parts = question.split("\nContext:", 1)
        original = parts[0][len("Question:"):].strip()
        context_block = parts[1].strip()
        if original:
            print(f"[main] Parsed clarification — original: '{original[:60]}' | context: '{context_block[:60]}'")
            return original, context_block

    return question, None


@app.post("/ask")
async def ask(req: AskRequest):
    if not req.question or not req.question.strip():
        def _err():
            yield _sse("error", {"message": "question must be a non-empty string."})
        return StreamingResponse(_err(), media_type="text/event-stream")

    if not req.thread_id or not req.thread_id.strip():
        def _err():
            yield _sse("error", {"message": "thread_id must be a non-empty string."})
        return StreamingResponse(_err(), media_type="text/event-stream")

    question, clarification_context = _parse_clarification(req.question, req.clarification_context)

    def event_stream():
        try:
            if req.force_research:
                gen = stream_research_agent(question, req.thread_id, clarification_context)
            else:
                gen = stream_run_agent(question, req.thread_id)

            for event in gen:
                yield _sse(event["event_type"], event["payload"])

        except Exception as exc:
            print(f"[main] Agent stream exception: {exc}")
            yield _sse("error", {"message": "Something went wrong. Please try again."})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/traces")
def list_traces(limit: int = 100):
    """Return full trace rows from both query_traces (sql agent) and
    research_traces (research agent), each tagged with its agent_type so the
    frontend can filter and render every column for the selected agent type.

    The two tables have different schemas (different validation/result fields),
    so we select * from each separately rather than UNION-ing a fixed column
    set — that way no field is dropped for either agent type."""
    try:
        conn = psycopg2.connect(DATABASE_URL)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM query_traces ORDER BY timestamp DESC LIMIT %s", (limit,)
            )
            sql_rows = [{"agent_type": "sql", **dict(row)} for row in cur.fetchall()]

            cur.execute(
                "SELECT * FROM research_traces ORDER BY timestamp DESC LIMIT %s", (limit,)
            )
            research_rows = [{"agent_type": "research", **dict(row)} for row in cur.fetchall()]
        conn.close()
    except Exception as exc:
        print(f"[main] /traces query failed: {exc}")
        raise HTTPException(status_code=500, detail="Failed to fetch traces.")

    traces = sorted(sql_rows + research_rows, key=lambda r: r["timestamp"], reverse=True)[:limit]

    return {"traces": traces, "count": len(traces)}
