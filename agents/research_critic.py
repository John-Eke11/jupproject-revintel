"""Critic decision: evaluates whether research findings sufficiently answer the question. Control
flow (empty-findings early exit, MAX_REVISIONS branching, report generation) lives in
research_graph.py's critic_node; this module owns only the LLM judgment."""
import json
from typing import Literal

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import config
from agents.identity import JUPITER_IDENTITY
from llm import date_context, structured_call

CRITIC_SYSTEM = (
    f"{JUPITER_IDENTITY}\n\n"
    "You are evaluating the quality of research gathered to answer a revenue manager's question.\n\n"
    "Before deciding, reason through:\n"
    "1. What are the key aspects the original question requires? List each one.\n"
    "2. Which aspects have sourced evidence in the findings? Name the finding.\n"
    "3. Which aspects have no evidence at all?\n"
    "4. Is any missing aspect critical enough to warrant a revision, or can it be inferred?\n\n"
    "Then decide your verdict.\n\n"
    "PASS if: at least 2 sourced findings address the key aspects of the question.\n"
    "REVISE if: a critical aspect has no evidence, a domain is entirely missing, or fewer than 2 sourced findings.\n"
    "If REVISE: provide 1-3 highly targeted additional_steps. Do not repeat steps already covered.\n\n"
    "CRITICAL CONSTRAINT for additional_steps: the researcher has NO access to Hotel Lisboa "
    "Central's internal reservation system, PMS, or database — only public web sources. Never "
    "propose a step that asks to analyze or retrieve the hotel's own internal data."
)


class CritiqueOutput(BaseModel):
    reasoning: str = Field(
        description="Walk through: what are the key aspects the question requires; which have "
        "sourced evidence (name the finding); which have none; is any missing aspect critical "
        "enough to warrant a revision, or can it be inferred."
    )
    verdict: Literal["pass", "revise"] = Field(description="pass if findings are sufficient; revise if there are significant gaps.")
    gaps: list[str] = Field(default_factory=list, description="Specific information gaps (empty if pass).")
    additional_steps: list[str] = Field(default_factory=list, description="1-3 targeted follow-up research steps to fill gaps (empty if pass).")


async def critique_research(question: str, findings: list[dict]) -> CritiqueOutput:
    synthesis_text = json.dumps({"findings": findings}, ensure_ascii=False)[:3000]
    user_content = f"Question: {question}\n\nSynthesis:\n{synthesis_text}"

    return await structured_call(
        CRITIC_SYSTEM, [HumanMessage(content=user_content)],
        config.RESEARCH_MODEL, CritiqueOutput, dynamic_suffix=date_context(),
    )
