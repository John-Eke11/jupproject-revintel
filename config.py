import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]
ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]

SQL_MODEL = os.environ.get("SQL_MODEL", "claude-sonnet-4-6")
RESEARCH_MODEL = os.environ.get("RESEARCH_MODEL", "claude-haiku-4-5-20251001")

PROPERTY_ID = int(os.environ.get("PROPERTY_ID", "1"))


def _non_negative_int_env(var_name: str, default: str) -> int:
    value = int(os.environ.get(var_name, default))
    if value < 0:
        raise ValueError(f"{var_name} must be >= 0, got {value}")
    return value


# Max SQL-execution-error retries (route/fix loop) before giving up.
SQL_MAX_RETRIES = _non_negative_int_env("SQL_MAX_RETRIES", "2")

# Max result-validation retries (regenerate SQL on a failed sanity check).
SQL_MAX_RESULT_RETRIES = _non_negative_int_env("SQL_MAX_RESULT_RETRIES", "2")

# Max critic-requested research revision passes.
RESEARCH_MAX_REVISIONS = _non_negative_int_env("RESEARCH_MAX_REVISIONS", "1")
