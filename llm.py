from datetime import date
from functools import lru_cache
from typing import TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, SystemMessage
from pydantic import BaseModel

import config

_T = TypeVar("_T", bound=BaseModel)

_MAX_TOKENS = 4096


@lru_cache(maxsize=None)
def get_llm(temperature: float = 0.0, model: str = None) -> ChatAnthropic:
    """Returns a memoized ChatAnthropic client for the given (temperature, model)."""
    return ChatAnthropic(
        model=model or config.SQL_MODEL,
        api_key=config.ANTHROPIC_API_KEY,
        temperature=temperature,
        max_tokens=_MAX_TOKENS,
    )


def date_context() -> str:
    """Returns today's date as an instruction for prompts that reason about time periods, recency,
    or "current"/"upcoming" framing."""
    today = date.today()
    return (
        f"Today's date is {today.isoformat()}. Always use this exact date — never rely on "
        "training data for the current date, month, or year. Compute all relative time "
        "periods (e.g. 'past 12 months', 'this year', 'upcoming', 'recent') from this date."
    )


def cached_system(text: str, dynamic_suffix: str = "") -> SystemMessage:
    """Wraps prompt text as a SystemMessage with an ephemeral cache breakpoint. If dynamic_suffix is
    given, appends it as a second, uncached content block after the breakpoint."""
    content = [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
    if dynamic_suffix:
        content.append({"type": "text", "text": dynamic_suffix})
    return SystemMessage(content=content)


async def structured_call(
    system_text: str, messages: list[BaseMessage], model: str, response_model: type[_T], dynamic_suffix: str = "",
) -> _T:
    """Calls model with structured output response_model, given system_text/dynamic_suffix (passed
    to cached_system) and messages (the human-turn message list)."""
    llm = get_llm(temperature=0.0, model=model)
    caller = llm.with_structured_output(response_model)
    return await caller.ainvoke([cached_system(system_text, dynamic_suffix), *messages])


async def free_text_call(
    system_text: str, messages: list[BaseMessage], model: str, dynamic_suffix: str = "",
) -> str:
    """Calls model for a free-text (non-structured-output) response, given system_text/dynamic_suffix
    (passed to cached_system) and messages (the human-turn message list)."""
    llm = get_llm(temperature=0.0, model=model)
    response = await llm.ainvoke([cached_system(system_text, dynamic_suffix), *messages])
    return (response.content or "").strip()
