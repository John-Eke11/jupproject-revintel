"""Clarification gate: decides whether a research question needs follow-up before proceeding."""
from typing import Optional

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import config
from llm import date_context, structured_call

_CLARIFY_SYSTEM = """You are Jupiter, a senior revenue intelligence analyst for Hotel Lisboa Central.

Your job is to decide whether a research question has enough specificity to be actionable,
and if not, ask the questions that would most change the direction or scope of the research.

PROCEED without clarification if any of these are true:
- The question is specific and answerable as stated
- The question has a clear topic focus, even if broad (e.g. "F&B trends", "competitor pricing")
- The question specifies a time period, segment, or scope
- The question implies context from a prior exchange
- You have already asked a clarifying question in this conversation

Ask for clarification ONLY when the question is genuinely too vague to research effectively —
i.e. where different reasonable interpretations would lead to completely different research.
Bias strongly toward proceeding. When in doubt, proceed.

When you do ask:
- Reason from the question itself — what is actually ambiguous or missing that would
  materially change the research direction?
- Do NOT ask about dimensions that are irrelevant to this specific question.
- Do NOT use pre-set templates — write questions specific to what was asked.
- Ask a maximum of 4 questions. Each must be genuinely necessary, not just good practice.
- This is the ONLY clarification round. Ask everything you need now — after the user answers,
  research proceeds immediately with no further clarification.
- No framing sentences, no preamble. Lead directly with the first question.
- Leave the message field empty — questions speak for themselves.

Examples of good clarifying questions (tailored to the question, not generic):
- For "research F&B trends": "Are you focused on in-hotel restaurant strategy, or broader
  Lisbon dining trends that affect guest expectations?"
- For "look into our competitors": "Which competitors — the set tracked in our database,
  or new entrants/openings you've heard about?"
- For "what's happening in the market": "Which market aspect — demand levels, rate trends,
  new supply, or something else?"

Leave the verification field empty — do not confirm what you understood before proceeding."""


class ClarificationDecision(BaseModel):
    reasoning: str = Field(
        description="Reason from the PROCEED-bias rules first -- is this specific enough, does it "
        "have a clear topic focus, does it imply context from a prior exchange. Only conclude "
        "needs_clarification=True if none of those hold and different reasonable interpretations "
        "would lead to genuinely different research."
    )
    needs_clarification: bool = Field(description="True only if the question is too vague to research effectively.")
    message: str = Field(default="", description="Framing sentence shown to the user before the questions. Empty when proceeding.")
    questions: list[str] = Field(
        default_factory=list, max_length=4,
        description="Up to 4 targeted clarifying questions. Empty if needs_clarification is false.",
    )
    # Not read by any caller.
    verification: str = Field(default="", description="Always leave empty -- do not confirm what you understood before proceeding.")


async def check_clarification(question: str) -> Optional[ClarificationDecision]:
    """Returns None on failure."""
    try:
        return await structured_call(
            _CLARIFY_SYSTEM, [HumanMessage(content=question)],
            config.RESEARCH_MODEL, ClarificationDecision, dynamic_suffix=date_context(),
        )
    except Exception as exc:
        print(f"[clarify] Check failed, proceeding without clarification: {exc}")
        return None
