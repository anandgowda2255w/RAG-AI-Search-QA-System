"""Keyword search (BM25) for English and Japanese."""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from ..ingestion.chunk import Chunk


@lru_cache(maxsize=50_000)
def tokens(text: str) -> tuple[str, ...]:
    """Words, plus character pairs for Japanese and Chinese, which have no spaces."""
    found = []
    for run in re.findall(
        r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u9fff]+",
        unicodedata.normalize("NFKC", text).lower(),
    ):
        if run[0].isascii() or len(run) == 1:
            found.append(run)
        else:
            found += [run[i : i + 2] for i in range(len(run) - 1)]
    return tuple(found)


def bm25(query: str, chunks: list[Chunk], k: int) -> list[int]:
    docs = [Counter(tokens(f"{c.document} {c.text}")) for c in chunks]
    average = sum(d.total() for d in docs) / max(len(docs), 1)
    scores = Counter()
    for term in set(tokens(query)):
        containing = sum(term in d for d in docs)
        idf = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
        for chunk, d in zip(chunks, docs):
            if tf := d[term]:
                scores[chunk.id] += (
                    idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * d.total() / average))
                )
    return [id for id, _ in scores.most_common(k)]
