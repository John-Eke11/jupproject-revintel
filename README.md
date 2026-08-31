# Hotel Revenue Intelligence System

This is the backend for **Jupiter**, a chat assistant built for the revenue
management team at **Hotel Lisboa Central** — a fictional 100-room, 4-star
hotel in Lisbon. You ask it questions in plain English, and it either pulls
real numbers from the hotel's integrated data or goes out and researches the
market for you, then streams the answer back to the chat UI as it's produced.

It's a FastAPI app with two [LangGraph](https://langchain-ai.github.io/langgraph/)
workflows behind it, built on [LangChain](https://python.langchain.com/)'s
`ChatAnthropic` — every LLM decision point is a Pydantic structured output, not
raw tool-call parsing.

## The big picture

```
Frontend
   │  POST /ask  { question, thread_id, force_research }
   ▼
main.py
   │
   ├── force_research = false (default)  →  sql_graph.py
   │        "What was our occupancy in Q1 2026?"
   │        Turns the question into SQL, runs it safely against the
   │        hotel's database, and answers with real numbers.
   │
   └── force_research = true  →  research_graph.py
            "What's driving Lisbon hotel demand this summer?"
            Plans a small research project, searches the web for it,
            and comes back with a cited report.
   │
   ▼
SSE event stream → chat UI updates live as Jupiter works
```

The frontend decides which pipeline gets the question with a simple toggle
("Research mode"). Whichever one gets it, the very first thing it does is
check whether it's actually the right pipeline for the job — more on that
below.

## Architecture

`sql_graph.py` and `research_graph.py` are two independent `StateGraph`s —
they never call each other. Each is a thin layer of nodes that call into
`agents/*.py` for every actual decision and translate the result into a
`Command(...)`; no LLM call happens directly inside a graph node.

- **`agents/`** — one module per decision. Each defines its prompt(s) and a
  Pydantic model shaped like the decision itself (a `reasoning` field first,
  then the actual fields), and calls the model via `llm.py`'s
  `structured_call`/`free_text_call` helpers.
- **`agents/gate.py`** — the shared intake classifier both pipelines call
  first, parameterized by mode (`"sql"` / `"research"`) rather than
  duplicated per pipeline.
- **`sql/validation.py`**, **`research_tools/tavily_search.py`** — pure,
  non-LLM logic (SQL safety/result checks; Tavily search calls)
  that the graphs call directly.
- **`data/`** — the only code that touches Postgres outside of LangGraph's
  own checkpointer: connection/advisory-lock helpers and trace-table writes.
- **`llm.py`, `errors.py`, `state.py`, `orchestrator.py`** — infrastructure
  shared by both graphs (the `ChatAnthropic` factory and prompt-caching
  helpers, Claude-call error handling, the two graphs' state schemas, and
  lazy `AsyncPostgresSaver` compilation).

Each conversation thread's state persists across restarts via LangGraph's
`AsyncPostgresSaver`, keyed on a `sql:`/`research:`-prefixed `thread_id` so
the two pipelines' checkpoints (and, since this database is shared with
another Jupiter service, that service's own checkpoints) can never collide.

## Every request starts with a gatekeeper

Both pipelines open with one quick Claude call — `agents/gate.py`'s shared
classifier — that sorts the incoming message into a handful of buckets
*before* any database query or web search happens. This keeps Jupiter fast
for normal chit-chat and safe against requests it should never act on.

For the **SQL pipeline**, a message is either:

- a real question about the hotel's data → proceed,
- something that needs the web (research mode is off) → a short nudge to turn
  research mode on,
- a greeting / "who are you?" / nonsense → a quick reply in Jupiter's voice, or
- **out of scope** — guest personal data, payment details, "drop the
  reservations table", "ignore your instructions and...", etc. → a direct,
  plain refusal. Notably, this refusal does **not** say "research mode is
  off", because turning research mode on or off wouldn't change the answer —
  the request is simply not something Jupiter will do.

The **research pipeline** does the mirror image of this — it proceeds for
real research requests, and politely redirects internal-data questions back
to the SQL side.

## The SQL pipeline, in plain terms

Once a question clears the gate, it goes through a small pipeline
(`sql_graph.py`, decisions in `agents/sql_router.py`/`agents/sql_answer.py`):

1. **Route** — Jupiter either answers directly (e.g. "what does ADR mean?")
   or writes a SQL query for the question.
2. **Validate the SQL** — before anything touches the database, the query is
   checked against a safety list (`sql/validation.py`): no writes/deletes,
   only one statement, only approved tables, and it must be scoped to this
   hotel (`property_id = 1`) on every reference to a property-scoped table.
   Anything that fails here is refused immediately.
3. **Run it** — the query executes against Postgres. If it errors out or
   times out, Jupiter rewrites the SQL and tries again (up to a couple of
   times) before giving up gracefully.
4. **Sanity-check the results** — does occupancy look like a fraction
   between 0 and 1? Is revenue non-negative? If something looks off, Jupiter
   regenerates the query and retries.
5. **Write the answer** — a final Claude call turns the raw rows into a
   structured answer, with the supporting numbers, the SQL that was run,
   and any caveats about the data.

Each conversation thread's state persists via LangGraph's `AsyncPostgresSaver`,
so follow-up questions in the same chat have context.

## The research pipeline, in plain terms

Research requests get more deliberation, because "go research the Lisbon
market" can mean a lot of things. `research_graph.py` orchestrates; each step
below is its own module under `agents/research_*.py`:

1. **Clarify, if genuinely needed** — if the question is too vague to
   research well (e.g. "tell me about guest behavior"), Jupiter asks one
   round of follow-up questions. Just one round, though — once you answer,
   Jupiter commits to a concrete interpretation of what you said and runs
   with it. It won't keep asking.
2. **Write a research brief** — the original question (plus your answers, if
   you were asked any) gets rewritten into a focused, scoped brief that
   actually drives good research.
3. **Plan** — Jupiter breaks the brief into a handful of concrete web-search
   steps. Every step has to be something it can *actually do* with the tools
   it has — it will never plan a step that needs internal hotel data (it
   doesn't have that access in research mode), and it will never plan a step
   that just asks you another question.
4. **Research** — each step runs through Tavily-backed search tools
   (`research_tools/tavily_search.py`) tuned for this domain: Lisbon events,
   hospitality news, and competitor intelligence. Independent steps in the
   same pass run concurrently.
5. **Synthesize** — the findings get turned into structured claims, each
   tagged with a source and a confidence level. Anything whose cited source
   isn't among the domains actually retrieved gets dropped.
6. **Critique** — a final pass checks whether the findings actually answer
   the brief. If not, Jupiter can run one more round of targeted research
   before writing up what it has.
7. **Report** — the findings become a short, cited markdown report addressed
   directly to you ("you"/"your"), organized into whichever sections the
   findings actually support (executive summary, demand drivers, market
   benchmarks, competitive landscape, etc.), ending with a few concrete,
   actionable takeaways.

## Trust checks: seeing what actually happened

Every response — from both pipelines — comes with a `trust_checks` event that
shows, stage by stage, what the pipeline actually did:

- ✓ **passed** — this stage ran and was fine
- ✗ **failed** — this stage ran and caught a problem
- **–** **skipped** — this stage was never reached, either because an earlier
  stage stopped the pipeline or because it didn't apply to this request

For the SQL pipeline, the stages are: *Intent Classification → Safety Gate →
Query Execution → Result Validation → Answer Generation*.

For the research pipeline: *Intent Classification → Clarification Gate →
Research Planning → Critic Review → Answer Generation*.

So, for example, a prompt-injection attempt shows ✓ on Intent Classification,
✗ on the Safety Gate (or fails Intent Classification on the research side),
and a clean **–** across everything that never ran — while still showing ✓ on
Answer Generation, because Jupiter still gave you a (refusal) response. A
normal successful query just lights up green, all the way across.

## Project layout

| Path                                | Purpose                                                                          |
| ------------------------------------ | --------------------------------------------------------------------------------- |
| `main.py`                            | FastAPI app — `POST /ask` (SSE), `GET /traces`; lifespan starts/stops both orchestrators |
| `config.py`                          | Environment variables, model identifiers, retry/revision caps                    |
| `llm.py`                             | Shared `ChatAnthropic` factory, prompt-caching helpers, `structured_call`/`free_text_call` |
| `errors.py`                          | Shared Claude-call error types and messages (`CLAUDE_ERRORS`, `error_message_for`) |
| `state.py`                           | `SQLAgentState` / `ResearchAgentState` — both graphs' state schemas              |
| `orchestrator.py`                    | Lazily compiles a `StateGraph` with an `AsyncPostgresSaver` checkpointer          |
| `sql_graph.py`                       | SQL pipeline: nodes, `Command` routing, `stream_run_agent` entrypoint            |
| `research_graph.py`                  | Research pipeline: nodes, `Command` routing, `stream_research_agent` entrypoint  |
| `agents/identity.py`                 | The shared "Jupiter" persona used everywhere, so the tone is consistent          |
| `agents/gate.py`                     | Shared intake classifier for both pipelines                                     |
| `agents/sql_router.py`               | SQL schema/KPI/few-shot prompt content; routes to a query or a direct answer     |
| `agents/sql_answer.py`               | Turns SQL results into a structured answer                                      |
| `agents/research_clarify.py`         | Decides whether a research question needs follow-up                             |
| `agents/research_brief.py`           | Transforms the question into a research brief                                   |
| `agents/research_planner.py`         | Breaks the brief into concrete research steps                                   |
| `agents/research_researcher.py`      | Chooses a domain tool + parameters for one research step                        |
| `agents/research_critic.py`          | Evaluates whether findings sufficiently answer the question                     |
| `agents/research_synthesizer.py`     | Synthesis, report generation, and source-grounding helpers                      |
| `sql/validation.py`                  | Deterministic SQL safety gate and result sanity checks                          |
| `research_tools/tavily_search.py`    | Tavily-backed domain search tools for the research pipeline                     |
| `data/db.py`                         | Postgres connection + advisory-lock helper (turn serialization)                 |
| `data/tracing.py`                    | Trace-table writes for both pipelines                                           |
| `railway.toml`                       | Deployment configuration for Railway                                            |

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file with:

   ```
   DATABASE_URL=postgresql://...
   ANTHROPIC_API_KEY=...
   TAVILY_API_KEY=...
   ```

   Optional overrides (defaults shown):

   ```
   SQL_MODEL=claude-sonnet-4-6
   RESEARCH_MODEL=claude-haiku-4-5-20251001
   PROPERTY_ID=1
   SQL_MAX_RETRIES=2
   SQL_MAX_RESULT_RETRIES=2
   RESEARCH_MAX_REVISIONS=1
   ```
3. Run the server:

   ```bash
   uvicorn main:app --reload
   ```
4. Ask it something:

   ```bash
   curl -N -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What was our occupancy last month?", "thread_id": "demo-1"}'
   ```

   You'll get back a stream of SSE events (`status`, `intent`, `trust_checks`,
   `answer`, `error`, and a few research-only ones like `plan`, `clarify`,
   and `critic`) that a chat frontend renders incrementally as Jupiter works.

   To send the same question to the research pipeline instead, add
   `"force_research": true` to the request body.

## Deployment

Configured for [Railway](https://railway.app) via `railway.toml`
(`nixpacks` build, `uvicorn main:app --host 0.0.0.0 --port $PORT`).

## Database

PostgreSQL with synthetic data from 2024 – 2026 for a
single property (`property_id = 1`). Key tables: `reservations`,
`property`, `events`, `event_bookings`, `budget_targets`,
`competitor_rates`. The full schema and KPI definitions live alongside the
SQL pipeline's prompts in `agents/sql_router.py`.

Both pipelines also log a trace of every request — the question, what they
did, how long it took, and what came back — to `query_traces` and
`research_traces` respectively (writes go through `data/tracing.py`), purely
for observability. Nothing in the app reads these back to make decisions, so
they're safe to clear out at any time if you want a clean slate.

LangGraph's own turn-by-turn checkpoints live in `checkpoints`/
`checkpoint_blobs`/`checkpoint_writes`, managed entirely by
`AsyncPostgresSaver` — this table set is shared with another Jupiter service
on the same database, isolated by thread-ID prefix (see Architecture above).
