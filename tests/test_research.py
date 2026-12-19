from collections import Counter
from evals.bench import load, corpus, metrics
from rag.retrieval.strategies import edges, lexical
from rag.ingestion.chunk import Chunk


def test_lock():
    cases = load()
    assert Counter(x["split"] for x in cases) == {
        "dev": 60,
        "validation": 40,
        "test": 80,
    }
    assert Counter(x["lang"] for x in cases) == {"ja": 90, "en": 90}
    assert all(
        len({x["split"] for x in cases if x["group"] == i}) == 1 for i in range(18)
    )
    docs = {c.document: c.text for c in corpus()}
    assert len(docs) == 40
    assert all(e["quote"] in docs[e["document"]] for x in cases for e in x["evidence"])


def test_graph():
    chunks = corpus()
    assert len(edges(chunks)) == 18
    assert len({x.document for x in lexical("remote work", chunks, 2, "graph")}) == 2


def test_recall():
    q = {"evidence": [dict(document="a", quote="ok"), dict(document="b", quote="ok")]}
    assert metrics([Chunk("wrong", document="a"), Chunk("ok", document="b")], q) == [
        0.5,
        0.5,
    ]
