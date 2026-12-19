"""Compare evidence retrieval using document and quote, independent of chunk IDs."""

from pathlib import Path
import json, hashlib, time
from rag.ingestion.chunk import Chunk
from rag.ingestion.splitter import split
from rag.retrieval.keyword import bm25

ROOT = Path(__file__).parent


def load():
    for name, h in json.loads((ROOT / "lock.json").read_text()).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != h:
            raise ValueError(name)
    return json.loads((ROOT / "cases.json").read_text())


def corpus(splitter=split):
    chunks = []
    for p in sorted((ROOT / "corpus").glob("*.md")):
        for text in splitter(p.read_text()):
            chunks.append(Chunk(text, id=len(chunks), document=p.name))
    return chunks


def metrics(ranked, case):
    ranks = [
        next(
            (
                i
                for i, c in enumerate(ranked[:5], 1)
                if c.document == e["document"] and e["quote"] in c.text
            ),
            0,
        )
        for e in case["evidence"]
    ]
    hits = [i for i in ranks if i]
    return [len(hits) / len(ranks), 1 / min(hits) if hits else 0]


def score(cases, rank):
    start = time.perf_counter()
    rows = [
        (q["lang"], *metrics(rank(q["question"]), q)) for q in cases if q["evidence"]
    ]

    def avg(a):
        return dict(
            n=len(a),
            recall5=round(sum(x[1] for x in a) / len(a), 4),
            mrr5=round(sum(x[2] for x in a) / len(a), 4),
        )

    return dict(
        **avg(rows),
        ja=avg([x for x in rows if x[0] == "ja"]),
        en=avg([x for x in rows if x[0] == "en"]),
        seconds=round(time.perf_counter() - start, 3),
    )


def baseline(cases):
    chunks = corpus()
    return score(cases, lambda q: [chunks[i] for i in bm25(q, chunks, 5)])


if __name__ == "__main__":
    results = {
        s: baseline([x for x in load() if x["split"] == s])
        for s in ("dev", "validation")
    }
    print(results)
    Path("reports/baseline.json").write_text(json.dumps(results, indent=2))
