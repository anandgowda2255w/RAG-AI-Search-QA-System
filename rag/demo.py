"""Immutable public demo. Never combine a hosted prompt with private uploads."""

import json
from functools import lru_cache
from pathlib import Path
from .config import env
from .ingestion.chunk import Chunk
from .ingestion.splitter import split

ROOT = Path(__file__).resolve().parents[1]


def enabled():
    return env("RAG_DEMO") == "1" and not json.loads(env("RAG_WORKSPACES", "{}"))


@lru_cache
def questions():
    return [
        q["question"]
        for name in ("questions", "cases")
        for q in json.loads((ROOT / "evals" / (name + ".json")).read_text())
    ]


class Demo:
    def __init__(self):
        self.rows = []
        for folder in (ROOT / "samples", ROOT / "evals" / "corpus"):
            for path in sorted(folder.glob("*.md")):
                for text in split(path.read_text()):
                    self.rows.append(
                        Chunk(text, id=len(self.rows) + 1, document=path.name)
                    )

    def documents(self):
        return [
            (n, sum(c.document == n for c in self.rows))
            for n in sorted({c.document for c in self.rows})
        ]

    def chunks(self):
        return list(self.rows)

    def models(self):
        return []

    def image(self, id):
        return None
