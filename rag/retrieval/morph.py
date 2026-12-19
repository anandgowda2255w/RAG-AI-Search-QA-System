from functools import lru_cache
import re
from .keyword import bm25
from ..ingestion.chunk import Chunk


@lru_cache
def tokenizer():
    from sudachipy import dictionary

    return dictionary.Dictionary().create()


@lru_cache(maxsize=4096)
def words(s):
    return " ".join(
        t.normalized_form().encode().hex()
        for t in tokenizer().tokenize(s)
        if re.search(r"\w", t.surface())
    )


def search(q, chunks, k):
    index = {c.id: c for c in chunks}
    rows = [Chunk(words(c.text), id=c.id) for c in chunks]
    return [index[i] for i in bm25(words(q), rows, k)]
