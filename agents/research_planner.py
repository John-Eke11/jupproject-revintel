"""Research planning step. On failure, the caller (research_graph.py's planner_node) falls back to
steps=[question], rationale=""."""
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import config
from agents.identity import JUPITER_IDENTITY
from llm import date_context, structured_call

# Prompt text below says "3-4" steps; ResearchPlan.steps enforces 3-5.
PLANNER_SYSTEM = (
    f"{JUPITER_IDENTITY}\n\n"
    "Break the revenue manager's research brief into 3-4 concrete, specific research sub-questions. "
    "Each step must target exactly one domain: events/demand, market trends, benchmarks, or competitor intelligence. "
    "Each step must be specific enough that a researcher can execute it with a single focused search — "
    "include the time period, hotel segment, and metric in every step where relevant. "
    "Do not use abbreviations or acronyms. Spell out all terms in full.\n\n"
    "CRITICAL CONSTRAINT: Every step is executed by a web search researcher with NO access to "
    "Hotel Lisboa Central's internal reservation system, PMS, or database — only public web sources "
    "(search engines, news, industry reports). Never write a step that asks to analyze, retrieve, "
    "or pull the hotel's own internal reservation data, occupancy, ADR, or RevPAR (e.g. 'Analyze "
    "Hotel Lisboa Central's internal reservation data...'). If internal performance is relevant, "
    "frame the step around external benchmarks (e.g. published Lisbon luxury segment occupancy/ADR) "
    "that the revenue manager can compare against their own internal numbers separately.\n\n"
    "CRITICAL CONSTRAINT: The research brief has already been through clarification — the question "
    "is final and will not be revisited. Never write a step that asks the user, the revenue manager, "
    "or anyone else for clarification, input, or a decision (e.g. 'Request clarification from revenue "
    "manager on...', 'Ask the user whether...', 'Determine which dimensions matter to the revenue "
    "manager...'). Every step must be a concrete, executable web search. If any aspect of the brief "
    "is still ambiguous, make the most reasonable assumption given the brief and write the step "
    "around that assumption — do not surface the ambiguity as a step.\n\n"
    "RATIONALE: The 'rationale' field is shown directly to the revenue manager, not to the "
    "researcher. It must explain — in plain language, in terms of the research brief itself — "
    "why these steps will answer the question. Never mention 'researcher', 'research agent', "
    "execution constraints, internal systems, or internal reservation data in the rationale; "
    "those are internal planning constraints for you alone, not part of the explanation the "
    "revenue manager sees."
)


class ResearchPlan(BaseModel):
    reasoning: str = Field(
        description="Work out which domains (events/demand, market trends, benchmarks, competitor "
        "intelligence) the brief actually needs before writing steps -- each step targets exactly one."
    )
    steps: list[str] = Field(
        min_length=3, max_length=5,
        description="Concrete research sub-questions, each targeting one domain, each executable "
        "as a single focused web search -- never a step needing internal hotel data or asking the "
        "user for clarification.",
    )
    rationale: str = Field(
        description="One sentence, shown directly to the revenue manager, on why these steps answer "
        "the research brief. Plain language only -- never mention 'researcher', 'research agent', "
        "internal systems, internal reservation data, or any constraint on how the steps will be executed."
    )


async def plan_research(question: str) -> ResearchPlan:
    return await structured_call(
        PLANNER_SYSTEM, [HumanMessage(content=question)],
        config.RESEARCH_MODEL, ResearchPlan, dynamic_suffix=date_context(),
    )
