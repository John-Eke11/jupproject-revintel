"""Researcher decision: chooses which of four domain tools to call for a research step, and with
what parameters."""
from typing import Literal, Union

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from typing_extensions import Annotated

import config
from agents.identity import JUPITER_IDENTITY
from llm import date_context, structured_call

RESEARCHER_SYSTEM = (
    f"{JUPITER_IDENTITY}\n\n"
    "You are executing a specific research step for a Lisbon hotel revenue question.\n\n"
    "First reason about which domain tool to call and what parameters to use. "
    "In your reasoning, address: Which of the four domain tools best matches this research question? "
    "What is the most effective query — broad enough to surface relevant signals but specific enough "
    "to avoid noise? Are there named events, time periods, or hotel segments that should be explicit "
    "in the parameters?\n\n"
    "Then choose exactly one domain tool based on your reasoning.\n\n"
    "Do not use abbreviations or acronyms in tool inputs — spell everything out in full."
)


class LisbonEventsCall(BaseModel):
    tool: Literal["search_lisbon_events"]
    date_range: str = Field(description="The period to search, e.g. 'June 2026', 'late June 2026', 'Q3 2026'.")
    event_type: Literal["congress", "sporting", "festival", "concert", "trade_show", "summit", "cultural", "all"] = Field(
        description="Event category filter. Use 'congress' for academic/professional conferences, "
        "'sporting' for marathons/triathlons/UEFA/cycling, 'festival' for music/arts festivals, "
        "'summit' for EU/political/diplomatic gatherings, 'cultural' for exhibitions/fashion/design weeks, "
        "'all' when unsure or multiple types are relevant."
    )
    specific_events: str = Field(
        default="",
        description="Optional. Comma-separated list of specific event names to search for individually, "
        "e.g. 'Web Summit, NOS Alive, Rock in Rio Lisboa'. Use when the research step identifies "
        "named events — this runs one targeted Tavily query per event.",
    )


class HospitalityNewsCall(BaseModel):
    tool: Literal["search_hospitality_news"]
    query: str
    recency: Literal["last_7_days", "last_30_days", "last_90_days", "last_12_months"]
    preferred_sources: list[
        Literal["skift", "phocuswire", "hospitalitynet", "hotel_news_now", "publituris", "turismo_de_portugal", "ine_portugal", "all"]
    ] = Field(default_factory=list)


class STRBenchmarksCall(BaseModel):
    tool: Literal["search_str_benchmarks"]
    metric: Literal["occupancy", "ADR", "RevPAR", "TRevPAR", "all"]
    time_period: str
    hotel_segment: Literal["3-star", "4-star", "5-star", "boutique", "all_segments"]
    additional_terms: str = Field(
        default="",
        description="Optional. Extra search terms to append — use when the research step names "
        "specific sources (e.g. 'JLL Cushman Wakefield HVS') or asks for a specific report type.",
    )


class CompetitorIntelCall(BaseModel):
    tool: Literal["search_competitor_intelligence"]
    query: str
    hotel_segment: Literal["3-star", "4-star", "5-star", "boutique", "all"]
    intelligence_type: Literal["rate_positioning", "promotions", "new_supply", "reputation", "distribution_strategy", "all"]


ToolCall = Annotated[
    Union[LisbonEventsCall, HospitalityNewsCall, STRBenchmarksCall, CompetitorIntelCall],
    Field(discriminator="tool"),
]


class ResearcherDecision(BaseModel):
    reasoning: str = Field(
        description="Which of the four domain tools best matches this research question? What is "
        "the most effective query -- broad enough to surface relevant signals but specific enough "
        "to avoid noise? Are there named events, time periods, or hotel segments that should be "
        "explicit in the parameters? This is the same judgment the old forced think-step made, now "
        "captured as a real field instead of a print()-only value."
    )
    choice: ToolCall


async def decide_research_step(step: str) -> ResearcherDecision:
    return await structured_call(
        RESEARCHER_SYSTEM, [HumanMessage(content=step)],
        config.RESEARCH_MODEL, ResearcherDecision, dynamic_suffix=date_context(),
    )
