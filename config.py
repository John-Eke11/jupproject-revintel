import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

ROUTER_MODEL = "claude-haiku-4-5-20251001"
SQL_MODEL = "claude-sonnet-4-6"
RESEARCH_MODEL = "claude-haiku-4-5-20251001"
