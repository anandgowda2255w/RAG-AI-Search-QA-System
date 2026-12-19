"""Search by meaning and by exact words, merged with reciprocal rank fusion."""

from collections import defaultdict

from ..ingestion.chunk import Chunk
from ..models import embeddings
from ..models.client import LLMError
from .keyword import bm25


def fuse(rankings: list[list[int]]) -> list[int]:
    scores = defaultdict(float)
    for ranking in rankings:
        for position, id in enumerate(ranking):
            scores[id] += 1 / (60 + position)
    return sorted(scores, key=scores.get, reverse=True)


def hybrid(store, queries: list[str], k: int = 12) -> list[Chunk]:
    chunks = store.chunks()
    from ..config import env
    from .strategies import expand, lexical

    mode = env("SEARCH_MODE", "hybrid")
    if mode == "graph":
        return expand(lexical(queries[0], chunks, k, "rewrite"), chunks)[:k]
    if mode in ("bm25", "rewrite", "sudachi", "fusion"):
        return lexical(queries[0], chunks, k, mode)
    rankings = [bm25(q, chunks, k) for q in queries]
    for model in store.models():
        try:
            for vector in embeddings.embed(queries, model, query=True):
                rankings.append(store.nearest(vector, model, k))
        except LLMError:
            pass  # keyword search still works
    if mode == "dense" and len(rankings) > len(queries):
        rankings = rankings[len(queries) :]
    by_id = {c.id: c for c in chunks}
    return [by_id[id] for id in fuse(rankings)[:k] if id in by_id]
