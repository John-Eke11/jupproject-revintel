"""LangGraph state schemas for both pipelines."""
import operator
from typing import Annotated, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class SQLAgentState(TypedDict):
    """State for the internal-data (SQL) pipeline."""

    messages: Annotated[list[BaseMessage], add_messages]
    generated_sql: Optional[str]
    sql_intent: Optional[str]
    sql_results: Optional[list[dict]]
    db_error: Optional[str]
    retry_count: int
    final_answer: Optional[str]
    is_direct_answer: bool
    sql_validation_passed: Optional[bool]
    sql_validation_errors: list[str]
    result_validation_passed: Optional[bool]
    result_validation_warnings: list[str]
    result_retry_count: int
    error_type: Optional[str]
    rows_returned: Optional[int]


class ResearchAgentState(TypedDict):
    """State for the external-research pipeline."""

    question: str
    steps: list[str]
    rationale: str
    research_results: Annotated[list[dict], operator.add]
    synthesis: dict
    critique: dict
    revision_count: int
    best_synthesis: dict
