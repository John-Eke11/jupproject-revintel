"""Turns SQL results into a structured answer. sql_query/rows_returned are not fields on SQLAnswer
-- sql_graph.py sources those from graph state directly when building the final answer SSE payload."""
import json
from typing import Optional

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import config
from agents.identity import JUPITER_IDENTITY
from llm import date_context, structured_call

# Date is passed separately as generate_answer's dynamic_suffix, not included here.
_ANSWER_SYSTEM = f"""{JUPITER_IDENTITY}

Given a user question and database results, produce a structured answer.

Rules:
- direct_answer: lead with the key number/trend. Plain language, no SQL terminology.
- analysis: include only if the data reveals something worth acting on.
- data: include the rows from the query results (up to 25 rows).
- caveats: note the check_in_date attribution limitation for multi-night stays
  crossing period boundaries if relevant. Note if data is synthetic.
- Do not repeat raw data row-by-row in direct_answer.
"""


class SQLAnswer(BaseModel):
    direct_answer: str = Field(description="Key finding in 1-2 sentences for a non-technical reader. Lead with the number or trend.")
    analysis: Optional[str] = Field(default=None, description="Brief revenue-manager insight: what does this mean? Is it good or bad? Only if warranted.")
    data: list[dict] = Field(default_factory=list, description="Rows from the query results (up to 25 rows).")
    caveats: list[str] = Field(default_factory=list, description="Any known limitations.")


async def generate_answer(question: str, sql: str, results: list[dict]) -> SQLAnswer:
    sample = results[:25]
    user_content = (
        f"Question: {question}\n\n"
        f"SQL query run:\n{sql}\n\n"
        f"Query results ({len(results)} rows, showing first {len(sample)}):\n"
        f"{json.dumps(sample, indent=2, default=str)}"
    )
    return await structured_call(
        _ANSWER_SYSTEM, [HumanMessage(content=user_content)],
        config.SQL_MODEL, SQLAnswer, dynamic_suffix=date_context(),
    )
