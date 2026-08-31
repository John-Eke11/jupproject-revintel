"""Transforms the user's question into a research brief via free-text generation."""
from typing import Optional

from langchain_core.messages import HumanMessage

import config
from agents.identity import JUPITER_IDENTITY
from llm import date_context, free_text_call

_BRIEF_SYSTEM = f"""{JUPITER_IDENTITY}

Transform the user's question into a precise, actionable research brief that will guide a
specialised research agent. The brief must be more specific than the original question.

Guidelines:
1. Maximise specificity — include all stated time horizons, segments, and topic constraints.
2. Fill unstated but necessary dimensions explicitly as open-ended rather than invented
   (e.g. "any hotel segment" if not specified, "H2 2026 or most recent available" if period is vague).
3. Do not invent details not mentioned by the user.
4. Write in first person from the user's perspective.
5. Do not use abbreviations or acronyms — spell everything out.
6. Keep it to 2-3 sentences maximum.

If "Clarifying context" is provided below the original question, the user has already answered
follow-up questions — this is the final round, no further clarification will be requested.
Commit to a single, concrete interpretation built directly from those answers, even if an answer
is itself broad or loosely worded (e.g. "guest behaviors", "Portugal in general") — read it as
the user's deliberate scope decision and state it as a firm fact in the brief, not as an open
question or unresolved dimension. Do not carry any remaining ambiguity forward.

Return only the research brief — no preamble, no commentary, no quotation marks."""


async def build_research_brief(question: str, clarification_context: Optional[str] = None) -> str:
    """Falls back to the original question (with context, if any) on failure."""
    brief_input = question
    if clarification_context:
        brief_input = (
            f"Original question: {question}\n\n"
            f"Clarifying context (the user's answers to follow-up questions):\n{clarification_context}"
        )
    try:
        brief = await free_text_call(
            _BRIEF_SYSTEM, [HumanMessage(content=brief_input)],
            config.RESEARCH_MODEL, dynamic_suffix=date_context(),
        )
        if brief:
            print(f"  [brief] {brief[:120]}")
            return brief
    except Exception as exc:
        print(f"[brief] Transform failed, using original question: {exc}")
    return brief_input
