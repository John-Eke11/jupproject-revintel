"""Shared Claude-call error types and messages."""
import anthropic
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

# Network/API-level failures.
API_ERRORS = (anthropic.APITimeoutError, anthropic.APIConnectionError, anthropic.APIError)

# API failures plus structured-output coercion failures (OutputParserException) and Pydantic
# validation failures (ValidationError).
CLAUDE_ERRORS = API_ERRORS + (OutputParserException, ValidationError)


def is_context_length_error(exc: Exception) -> bool:
    """Returns True if exc indicates the request exceeded the model's context length."""
    text = str(exc).lower()
    return "prompt is too long" in text or "context length" in text or "maximum context length" in text


GENERIC_ERROR_MESSAGE = "Something went wrong generating your response. Please try again in a moment."
CONTEXT_LENGTH_ERROR_MESSAGE = "This conversation has gotten too long for me to keep track of. Please start a new conversation to continue."


def error_message_for(exc: Exception) -> str:
    return CONTEXT_LENGTH_ERROR_MESSAGE if is_context_length_error(exc) else GENERIC_ERROR_MESSAGE
