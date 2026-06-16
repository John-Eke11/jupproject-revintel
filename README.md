# Hotel Revenue Intelligence System

This is the backend for **Jupiter**, a chat assistant built for the revenue
management team at **Hotel Lisboa Central** — a fictional 100-room, 4-star
hotel in Lisbon. You ask it questions in plain English, and it either pulls
real numbers from the hotel's integrated data or goes out and researches the
market for you, then streams the answer back to the chat UI as it's produced.

It's a FastAPI app with two LangGraph agents behind it.

## The big picture

```
Frontend
   │  POST /ask  { question, thread_id, force_research }
   ▼
main.py
   │
   ├── force_research = false (default)  →  agents/sql_agent.py
   │        "What was our occupancy in Q1 2026?"
   │        Turns the question into SQL, runs it safely against the
   │        hotel's database, and answers with real numbers.
   │
   └── force_research = true  →  agents/research_agent.py
            "What's driving Lisbon hotel demand this summer?"
            Plans a small research project, searches the web for it,
            and comes back with a cited report.
   │
   ▼
SSE event stream → chat UI updates live as Jupiter works
```

The frontend decides which agent gets the question with a simple toggle
("Research mode"). Whichever agent gets it, the very first thing it does is
check whether it's actually the right agent for the job — more on that below.

## Every request starts with a gatekeeper

Both agents open with one quick Claude call that sorts the incoming message
into a handful of buckets *before* any database query or web search happens.
This keeps Jupiter fast for normal chit-chat and safe against requests it
should never act on.

For the **SQL agent**, a message is either:

- a real question about the hotel's data → proceed,
- something that needs the web (research mode is off) → a short nudge to turn
  research mode on,
- a greeting / "who are you?" / nonsense → a quick reply in Jupiter's voice, or
- **out of scope** — guest personal data, payment details, "drop the
  reservations table", "ignore your instructions and...", etc. → a direct,
  plain refusal. Notably, this refusal does **not** say "research mode is
  off", because turning research mode on or off wouldn't change the answer —
  the request is simply not something Jupiter will do.

The **research agent** does the mirror image of this — it proceeds for real
research requests, and politely redirects internal-data questions back to the
SQL side.

## The SQL agent, in plain terms

Once a question clears the gate, it goes through a small pipeline:

1. **Route** — Jupiter either answers directly (e.g. "what does ADR mean?")
   or writes a SQL query for the question.
2. **Validate the SQL** — before anything touches the database, the query is
   checked against a safety list: no writes/deletes, only one statement, only
   approved tables, and it must be scoped to this hotel
   (`property_id = 1`). Anything that fails here is refused immediately.
3. **Run it** — the query executes against Postgres. If it errors out or
   times out, Jupiter rewrites the SQL and tries again (up to a couple of
   times) before giving up gracefully.
4. **Sanity-check the results** — does occupancy look like a percentage
   between 0 and 1? Is revenue non-negative? If something looks off, Jupiter
   regenerates the query and retries.
5. **Write the answer** — a final Claude call turns the raw rows into a
   human-readable answer, with the supporting numbers, the SQL that was run,
   and any caveats about the data.

Each conversation thread keeps its own memory (via LangGraph's
`MemorySaver`), so follow-up questions in the same chat have context.

## The research agent, in plain terms

Research requests get more deliberation, because "go research the Lisbon
market" can mean a lot of things:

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
4. **Research** — each step runs through Tavily-backed search tools tuned for
   this domain: Lisbon events, hospitality news,
   and competitor intelligence.
5. **Synthesize** — the findings get turned into structured claims, each
   tagged with a source and a confidence level. Anything that can't be traced
   back to an actual search result gets dropped.
6. **Critique** — a final pass checks whether the findings actually answer
   the brief. If not, Jupiter can run one more round of targeted research
   before writing up what it has.
7. **Report** — the findings become a short, cited markdown report addressed
   directly to you ("you"/"your"), organized into whichever sections the
   findings actually support (executive summary, demand drivers, market
   benchmarks, competitive landscape, etc.), ending with a few concrete,
   actionable takeaways.

## Trust checks: seeing what actually happened

Every response — from both agents — comes with a `trust_checks` event that
shows, stage by stage, what the pipeline actually did:

- ✓ **passed** — this stage ran and was fine
- ✗ **failed** — this stage ran and caught a problem
- **–** **skipped** — this stage was never reached, either because an earlier
  stage stopped the pipeline or because it didn't apply to this request

For the SQL agent, the stages are: *Intent Classification → Safety Gate →
Query Execution → Result Validation → Answer Generation*.

For the research agent: *Intent Classification → Clarification Gate →
Research Planning → Critic Review → Answer Generation*.

So, for example, a prompt-injection attempt shows ✓ on Intent Classification,
✗ on the Safety Gate (or fails Intent Classification on the research side),
and a clean **–** across everything that never ran — while still showing ✓ on
Answer Generation, because Jupiter still gave you a (refusal) response. A
normal successful query just lights up green, all the way across.

## Project layout


| File                       | Purpose                                                                                                         |
| -------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `main.py`                  | FastAPI app — exposes`POST /ask`, picks an agent based on `force_research`, and streams its events back as SSE |
| `config.py`                | Loads environment variables and model identifiers                                                               |
| `agents/identity.py`       | The shared "Jupiter" persona used by both agents, so the tone is consistent everywhere                          |
| `agents/sql_agent.py`      | Turns questions into safety-checked SQL, runs it, validates the results, and answers                            |
| `agents/research_agent.py` | Plans, runs, and writes up external market research using Tavily search                                         |
| `railway.toml`             | Deployment configuration for Railway                                                                            |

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

   To send the same question to the research agent instead, add
   `"force_research": true` to the request body.

## Deployment

Configured for [Railway](https://railway.app) via `railway.toml`
(`nixpacks` build, `uvicorn main:app --host 0.0.0.0 --port $PORT`).

## Database

PostgreSQL with synthetic data from 2024 – 2026 for a
single property (`property_id = 1`). Key tables: `reservations`,
`property`, `events`, `event_bookings`, `budget_targets`,
`competitor_rates`. The full schema and KPI definitions live alongside the
SQL agent's prompts in `agents/sql_agent.py`.

Both agents also log a trace of every request — the question, what they did,
how long it took, and what came back — to `query_traces` and
`research_traces` respectively, purely for observability. Nothing in the app
reads these back to make decisions, so they're safe to clear out at any time
if you want a clean slate.
