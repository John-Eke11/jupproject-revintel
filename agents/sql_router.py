"""SQL prompt content (schema, KPI formulas, few-shot examples, SQL rules) and the two structured
decisions decide_sql (may answer directly or run a query) and fix_sql (always produces a corrected
query)."""
from typing import Literal, Optional

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

import config
from agents.identity import JUPITER_IDENTITY
from llm import date_context, structured_call

# ── Prompts ──────────────────────────────────────────────────────────────────

_SCHEMA = """
Database: PostgreSQL — Hotel Lisboa Central (100-room 4-star hotel in Lisbon)
Data range: January 2024 – December 2026

Tables:

property (property_id, property_name, total_rooms, star_rating, city)

reservations (
    booking_id, property_id, guest_id, event_booking_id,
    booking_date, check_in_date, check_out_date,
    length_of_stay,           -- nights (= check_out_date - check_in_date)
    lead_time_days,           -- days between booking_date and check_in_date
    guest_country, guest_segment, booking_channel, room_type,
    commission_rate, rate_per_night, net_rate_per_night,
    total_room_revenue, fnb_revenue, spa_revenue, total_revenue,
    booking_status            -- 'confirmed' | 'checked_out' | 'cancelled' | 'no_show'
)
  guest_segment:   'leisure' | 'corporate' | 'group'
  booking_channel: 'direct' | 'booking_com' | 'expedia' | 'corporate_account' | 'travel_agent'
  room_type:       'standard' | 'superior' | 'deluxe' | 'suite'
  booking_status rules:
    'checked_out' = stay completed → use for ALL historical occupancy and revenue queries
    'confirmed'   = future/upcoming → use only for forward-looking data (pace, on-the-books)
    'cancelled' / 'no_show' = exclude from occupancy and revenue unless explicitly asked

events (
    event_id, event_name, event_type, event_start_date, event_end_date,
    historical_rate_uplift, is_recurring
)
  event_type: 'holiday' | 'festival' | 'sporting' | 'congress'
  Event names: "<Base Name> <Year>" — year from event_end_date.
  Base names: 'Ironman Cascais', 'Web Summit', 'Rock in Rio Lisboa',
              'New Year', 'Easter Weekend', 'Christmas Period', 'Peak Summer',
              'Estoril Open Tennis', 'Festas de Lisboa - Santo Antonio', 'Carnival'
  NOTE: no room_type, booking_channel, or revenue columns — those are in reservations.
  To analyse reservations during events:
    JOIN reservations r ON r.check_in_date BETWEEN e.event_start_date AND e.event_end_date

event_bookings (
    event_booking_id, property_id, booking_date,
    client_name, event_name,
    event_type,               -- 'meeting' | 'conference' | 'wedding' | 'dinner'
    num_rooms, group_rate_per_night, num_nights,
    associated_room_revenue,  -- = num_rooms * group_rate_per_night * num_nights
    space_revenue, catering_revenue, av_revenue,
    total_event_revenue       -- = space_revenue + catering_revenue + av_revenue
)
  Internal group/event business. Not linked to the events table.

budget_targets (
    budget_id, property_id,
    month,                    -- DATE, always first of month
    target_occupancy, target_adr, target_fnb_revenue, target_spa_revenue
)

competitor_rates (
    rate_id, stay_date, hotel_name, hotel_star_rating, channel, room_type, rate_per_night
)
  Hotels: 'Hotel Lisboa Central' (us), 'Estoril Palace Suites', 'Hotel Cascais Bay',
          'Sintra Garden Hotel', 'Lisbon Metro Inn'
  channel: 'direct' | 'booking_com' | 'expedia'
"""

_KPI_FORMULAS = """
Hospitality KPI formulas (always use these exact definitions):

  rooms_available = p.total_rooms * days_in_period
  rooms_sold      = SUM(r.length_of_stay)

  Occupancy  = rooms_sold / rooms_available
  ADR        = SUM(r.total_room_revenue) / rooms_sold
  RevPAR     = SUM(r.total_room_revenue) / rooms_available
  Net ADR    = SUM(r.net_rate_per_night * r.length_of_stay) / rooms_sold
  Net RevPAR = SUM(r.net_rate_per_night * r.length_of_stay) / rooms_available

  TRevPAR = (SUM(r.total_revenue) + event_bookings_revenue) / rooms_available
    -- event_bookings_revenue = space + catering + AV only (NOT associated_room_revenue)
    -- subquery: SELECT COALESCE(SUM(total_event_revenue),0) FROM event_bookings
    --           WHERE property_id={property_id} AND booking_date>=from_date AND booking_date<to_date

  Cancellation Rate = COUNT(*) FILTER (WHERE booking_status='cancelled') / NULLIF(COUNT(*),0)
  No-Show Rate      = COUNT(*) FILTER (WHERE booking_status='no_show')   / NULLIF(COUNT(*),0)
    -- both: filter on booking_date for the period, NOT check_in_date
    --       denominator = all bookings including cancelled/no_show

  days_in_period = to_date::date - from_date::date  (always >= from_date AND < to_date)
  For a full calendar month: (bt.month + INTERVAL '1 month')::date - bt.month::date

  Standard filter for RevPAR / ADR / occupancy:
    WHERE r.property_id = {property_id}
      AND r.booking_status = 'checked_out'
      AND r.check_in_date >= from_date
      AND r.check_in_date <  to_date
"""

_FEW_SHOT_EXAMPLES = """
-- Q: What was our occupancy last month?
SELECT
  MAX(p.total_rooms)                                                             AS total_rooms,
  SUM(r.length_of_stay)                                                          AS rooms_sold,
  MAX(p.total_rooms) * (DATE_TRUNC('month', CURRENT_DATE)::date
    - DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month')::date)              AS rooms_available,
  ROUND(SUM(r.length_of_stay)::numeric / NULLIF(
    MAX(p.total_rooms) * (DATE_TRUNC('month', CURRENT_DATE)::date
    - DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month')::date), 0), 4)      AS occupancy
FROM reservations r
JOIN property p ON p.property_id = r.property_id
WHERE r.property_id = {property_id}
  AND r.booking_status = 'checked_out'
  AND r.check_in_date >= DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month')::date
  AND r.check_in_date <  DATE_TRUNC('month', CURRENT_DATE)::date;

-- Q: Which booking channel generated the most revenue this year?
SELECT booking_channel, SUM(total_revenue)::numeric AS total_revenue
FROM reservations
WHERE property_id = {property_id}
  AND booking_status = 'checked_out'
  AND check_in_date >= DATE_TRUNC('year', CURRENT_DATE)::date
  AND check_in_date <  CURRENT_DATE
GROUP BY booking_channel
ORDER BY total_revenue DESC;

-- Q: Average length of stay for corporate guests?
SELECT ROUND(AVG(length_of_stay)::numeric, 2) AS avg_length_of_stay
FROM reservations
WHERE property_id = {property_id}
  AND booking_status = 'checked_out'
  AND guest_segment = 'corporate';

-- Q: How was our channel performance in April 2026 compared to the same time last year?
-- RULE: any question comparing two periods requires one CTE per period, then a JOIN.
WITH cy AS (
    SELECT
        booking_channel,
        SUM(r.length_of_stay)                                                          AS rooms_sold,
        ROUND(SUM(r.total_room_revenue)::numeric / NULLIF(SUM(r.length_of_stay), 0), 2) AS adr,
        SUM(r.total_revenue)::numeric                                                   AS total_revenue
    FROM reservations r
    WHERE r.property_id = {property_id}
      AND r.booking_status = 'checked_out'
      AND r.check_in_date >= DATE '2026-04-01'
      AND r.check_in_date <  DATE '2026-05-01'
    GROUP BY booking_channel
),
py AS (
    SELECT
        booking_channel,
        SUM(r.length_of_stay)                                                          AS rooms_sold,
        ROUND(SUM(r.total_room_revenue)::numeric / NULLIF(SUM(r.length_of_stay), 0), 2) AS adr,
        SUM(r.total_revenue)::numeric                                                   AS total_revenue
    FROM reservations r
    WHERE r.property_id = {property_id}
      AND r.booking_status = 'checked_out'
      AND r.check_in_date >= DATE '2025-04-01'
      AND r.check_in_date <  DATE '2025-05-01'
    GROUP BY booking_channel
)
SELECT
    COALESCE(cy.booking_channel, py.booking_channel)                                    AS booking_channel,
    cy.rooms_sold                                                                        AS rooms_sold_cy,
    py.rooms_sold                                                                        AS rooms_sold_py,
    cy.adr                                                                               AS adr_cy,
    py.adr                                                                               AS adr_py,
    cy.total_revenue                                                                     AS total_revenue_cy,
    py.total_revenue                                                                     AS total_revenue_py,
    ROUND((cy.total_revenue - py.total_revenue) / NULLIF(py.total_revenue, 0) * 100, 1) AS revenue_pct_chg
FROM cy
FULL OUTER JOIN py ON cy.booking_channel = py.booking_channel
ORDER BY COALESCE(cy.total_revenue, 0) DESC;
"""


def _build_system_prompt() -> str:
    """Builds the SQL router/fix system prompt with config.PROPERTY_ID baked in. Does not include
    the date -- see date_context, passed separately as decide_sql/fix_sql's dynamic_suffix."""
    property_id = config.PROPERTY_ID
    return f"""{JUPITER_IDENTITY}

You are deciding how to answer the user's question -- either by running one PostgreSQL
SELECT or WITH...SELECT query against the hotel's database, or by answering directly.

══ WHEN TO RUN A QUERY (action="run_query") ══
- The question requires specific numbers, metrics, or trends from the database
- The question asks about actual performance (occupancy, revenue, ADR, bookings, etc.)
- Fresh data not already in the conversation

══ WHEN TO RESPOND DIRECTLY (action="answer_directly") ══
- General introductions about who you are, what you do, or about the conversation so far
- Definitions or explanations (e.g. "what is RevPAR?")
- Opinion or analysis of data already in the conversation
- General hospitality industry knowledge or benchmarks
- Current date/month/year — use the date given to you in this system prompt, never query the database for it
- Requests to modify, delete, or write data — decline politely

══ DIRECT RESPONSE RULES (applies whenever action is answer_directly) ══
- Never mention SQL, SELECT, queries, tables, columns, or any database concept
- Never reference the tool name or describe how the system works internally
- NEVER list or expose the database schema or table names
- DON'T mention what database tables you have access to or what is contained in those tables
- Respond as a knowledgeable hotel revenue analyst speaking to a revenue manager
- Keep refusals brief and business-focused — offer a relevant analytical alternative if one exists

══ DATABASE SCHEMA ══
{_SCHEMA}

══ KPI FORMULAS ══
{_KPI_FORMULAS.format(property_id=property_id)}

══ FEW-SHOT EXAMPLES ══
{_FEW_SHOT_EXAMPLES.format(property_id=property_id)}

══ SQL RULES ══
1. Always filter reservations by property_id = {property_id} unless about competitors.
2. Qualify property_id with table alias: r.property_id = {property_id} (never bare).
3. Map user input "Iron Man" → "Ironman" in ILIKE patterns.
4. Use EXACT column names: guest_segment, booking_channel, room_type,
   booking_status, check_in_date, total_room_revenue.
5. Table aliases: r=reservations, p=property, e=events,
   eb=event_bookings, bt=budget_targets, cr=competitor_rates.
   CTEs use descriptive names — never reuse a table alias.
6. Historical occupancy/revenue: filter booking_status = 'checked_out' only.
   Occupancy MUST be expressed as a decimal (0–1 range), never as a percentage.
   Formula: SUM(length_of_stay) / NULLIF(MAX(total_rooms) * days_in_period, 0)
   Do NOT multiply by 100. Do NOT use ROUND to 2 decimal places on occupancy — use 4.
7. Include 'confirmed' only for future/upcoming booking questions.
8. Never include 'cancelled' or 'no_show' unless explicitly asked.
9. Cancellation/no-show rate: use booking_date (not check_in_date) as period filter.
10. Always NULLIF for division. Cast revenue aggregates to ::numeric.
11. Always MAX(p.total_rooms) alongside aggregate functions.
12. Period comparisons (YoY, MoM, vs budget, vs prior quarter) AND multi-step KPIs
    (pace, ARI, TRevPAR, budget variance): ALWAYS use CTEs — one CTE per period or
    dataset, joined in the final SELECT. A question mentioning "compared to",
    "vs", "year-over-year", "last year", or "same period" MUST produce a WITH...
    query containing at least two CTEs. Never answer a comparison with a
    single-period filter.
13. Every query is self-contained. All CTEs defined with WITH in the same statement.
14. Every column in a JOIN ON clause must be in the CTE's SELECT list.
15. Add LIMIT 50 to row-level queries; aggregates do not need a limit.
16. Output raw SQL only — no markdown, no code fences, no explanation.
"""

# Precomputed once at import time.
_SYSTEM_PROMPT = _build_system_prompt()


# ── Structured decisions ──────────────────────────────────────────────────────


class SQLRouterDecision(BaseModel):
    """The first routing decision for a fresh question: either run a query or answer directly."""

    reasoning: str = Field(
        description="First decide whether this needs the database at all (see WHEN TO RUN A "
        "QUERY / WHEN TO RESPOND DIRECTLY rules above), then, only if it does, work out the query."
    )
    action: Literal["run_query", "answer_directly"]
    query: Optional[str] = Field(
        default=None,
        description="Required if action is run_query. A valid PostgreSQL SELECT or WITH...SELECT "
        "query following all SQL RULES. Raw SQL only -- no markdown, no code fences.",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Required if action is run_query. One sentence describing what this query is "
        "calculating and why, e.g. 'Calculating monthly occupancy for Q1 2025 to answer the trend question.'",
    )
    direct_answer: Optional[str] = Field(
        default=None,
        description="Required if action is answer_directly. Follows the DIRECT RESPONSE RULES exactly.",
    )


class SQLFixDecision(BaseModel):
    """Regenerates SQL after a validation/execution/result failure."""

    reasoning: str = Field(description="Work through what went wrong with the prior query and what the fix needs to change.")
    query: str = Field(description="The corrected PostgreSQL SELECT or WITH...SELECT query, following all SQL RULES. Raw SQL only.")
    intent: str = Field(description="One sentence describing what this corrected query is calculating and why.")


async def decide_sql(messages: list[BaseMessage]) -> SQLRouterDecision:
    return await structured_call(_SYSTEM_PROMPT, messages, config.SQL_MODEL, SQLRouterDecision, dynamic_suffix=date_context())


async def fix_sql(messages: list[BaseMessage]) -> SQLFixDecision:
    return await structured_call(_SYSTEM_PROMPT, messages, config.SQL_MODEL, SQLFixDecision, dynamic_suffix=date_context())
