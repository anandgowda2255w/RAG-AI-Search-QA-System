"""Settings, read from the environment or a .env file."""

import os

from dotenv import load_dotenv

load_dotenv()

# Length of every embedding vector
DIMENSIONS = 1024


def env(name: str, default: str = "") -> str:
    return os.getenv(name) or default


for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[name] = "false"
