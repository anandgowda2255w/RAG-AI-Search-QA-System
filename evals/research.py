"""Run individual ablations on validation only, using the same query IDs."""

from pathlib import Path
import json, sys, os
from .bench import load, score, corpus
from rag.retrieval.strategies import lexical, chunk, fuse
from rag.models.local import encode
from rag.guardrails.questions import is_injection

cases = [x for x in load() if x["split"] == "validation"]
chunks = corpus()


def evaluate(name, rank):
    report = score(cases, rank)
    print(name, report, flush=True)
    Path(f"reports/{name}.json").write_text(json.dumps(report, indent=2))


if sys.argv[1] == "lexical":
    for mode in ("bm25", "rewrite", "graph", "sudachi", "fusion"):
        evaluate(mode, lambda q: lexical(q, chunks, mode=mode))
    for mode in ("fixed", "section", "sentence"):
        parts = corpus(lambda t: chunk(t, mode))
        evaluate(mode, lambda q: lexical(q, parts))
elif sys.argv[1] == "rerank":

    def rank(q):
        hits = [c for c in lexical(q, chunks, k=6) if not is_injection(c.text)]
        if not hits:
            return []
        scores = encode([(q, c.text) for c in hits], rank=True)
        return [hits[i] for i in (-scores).argsort()]

    evaluate("crossencoder", rank)
elif sys.argv[1] == "dense":
    vectors = encode([c.text for c in chunks])

    def dense(q):
        return (-(vectors @ encode([q], query=True)[0])).argsort()[:12].tolist()

    evaluate("dense", lambda q: [chunks[i] for i in dense(q)])
    evaluate(
        "hybrid",
        lambda q: [
            chunks[i] for i in fuse([dense(q), [c.id for c in lexical(q, chunks)]])
        ],
    )
    parts = corpus(lambda t: chunk(t, "semantic"))
    evaluate("semantic", lambda q: lexical(q, parts))
