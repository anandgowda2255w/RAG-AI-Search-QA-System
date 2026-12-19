"""What the agent knows while it works."""

from typing import TypedDict

from ..ingestion.chunk import Chunk


class Claim(TypedDict):
    text: str
    quote: str
    source: Chunk


class State(TypedDict, total=False):
    question: str
    history: list[tuple[str, str]]  # (question, answer), oldest first
    queries: list[str]
    sources: list[Chunk]
    hidden: int
    draft: list[Claim]
    claims: list[Claim]
    missing: str
    rounds: int
    answer: str
    provider: str
