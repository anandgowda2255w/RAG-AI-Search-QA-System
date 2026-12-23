"""Challenge set: ordinary policies without shared workflow numbers, asked about in varied wording.

    python -m evals.challenge dev                 development questions
    python -m evals.challenge test --save NAME    held-out questions, written to reports/challenge-NAME.json
    python -m evals.challenge dev --gate NAME     fail when worse than reports/challenge-NAME.json

The questions were written and locked before the search was changed, and topics never cross the split. The author of
the questions also wrote the system, and every policy is fictional: read the numbers as a comparison between
versions, not as accuracy on real documents.
"""

import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from rag import service
from rag.guardrails.grounding import normalize
from rag.guardrails.questions import check_question
from rag.ingestion.chunk import Chunk
from rag.ingestion.splitter import split

ROOT = Path(__file__).parent / "challenge"


def load(part=None):
    lock = json.loads((ROOT / "lock.json").read_text(encoding="utf-8"))
    for name, digest in lock.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the locked release")
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    return [c for c in cases if part in (None, c["split"])]


def corpus():
    """Both halves share one library, so documents from the other half act as distractors."""
    chunks = []
    for path in sorted((ROOT / "corpus").glob("*.md")):
        for text in split(path.read_text(encoding="utf-8")):
            chunks.append(Chunk(text, id=len(chunks) + 1, document=path.name))
    return chunks


def matches(claim, evidence) -> bool:
    quote, expected = normalize(claim["quote"]), normalize(evidence["quote"])
    return claim["source"].document == evidence["document"] and (
        expected in quote or quote in expected
    )


def judge(case, state) -> dict:
    """What happened to one question. A true quote that was not asked for counts as wrong."""
    claims, evidence = state["claims"], case["evidence"]
    good = [c for c in claims if any(matches(c, e) for e in evidence)]
    found = [e for e in evidence if any(matches(c, e) for c in claims)]
    if not evidence:
        outcome = "wrong" if claims else "refused"
    elif not claims:
        outcome = "missed"
    elif len(good) < len(claims):
        outcome = "wrong"
    elif len(found) < len(evidence):
        outcome = "incomplete"
    # A question with an unanswerable half has to say that something is missing
    elif case.get("missing") and not state.get("unsupported"):
        outcome = "incomplete"
    else:
        outcome = "correct"
    return dict(outcome=outcome, claims=len(claims), good=len(good))


def rank_metrics(sources, evidence):
    """Recall@5 and reciprocal rank over documents, whichever sentence is quoted in the end."""
    names = list(dict.fromkeys(c.document for c in sources))[:5]
    wanted = {e["document"] for e in evidence}
    hits = [names.index(d) + 1 for d in wanted if d in names]
    return len(hits) / len(wanted), 1 / min(hits) if hits else 0.0


def evaluate(part, answer=service.excerpt, chunks=None):
    chunks = chunks or corpus()
    rows, times = [], []
    for case in load(part):
        started = time.perf_counter()
        refused = check_question(case["question"])
        state = dict(claims=[], sources=[]) if refused else answer(chunks, case["question"])
        times.append(1000 * (time.perf_counter() - started))
        row = dict(
            id=case["id"], lang=case["lang"], category=case["category"], **judge(case, state)
        )
        if case["evidence"]:
            row["recall"], row["rr"] = rank_metrics(state["sources"], case["evidence"])
        rows.append(row)
    answerable = [r for r in rows if "recall" in r]
    negative = [r for r in rows if "recall" not in r]
    claims = sum(r["claims"] for r in rows)
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["category"]][0] += r["outcome"] in ("correct", "refused")
        by[r["category"]][1] += 1

    def share(items, outcome):
        return round(sum(r["outcome"] == outcome for r in items) / len(items), 4)

    return dict(
        n=len(rows),
        answerable=len(answerable),
        negative=len(negative),
        answer_accuracy=share(answerable, "correct"),
        wrong_answer_rate=share(rows, "wrong"),
        refusal_accuracy=share(negative, "refused"),
        false_refusal_rate=share(answerable, "missed"),
        citation_precision=round(sum(r["good"] for r in rows) / claims, 4) if claims else None,
        document_recall5=round(statistics.mean(r["recall"] for r in answerable), 4),
        document_mrr5=round(statistics.mean(r["rr"] for r in answerable), 4),
        languages={
            k: share([r for r in answerable if r["lang"] == k], "correct") for k in ("en", "ja")
        },
        categories={k: f"{a}/{b}" for k, (a, b) in sorted(by.items())},
        p50_ms=round(statistics.median(times), 2),
        p95_ms=round(sorted(times)[int(0.95 * len(times)) - 1], 2),
        failures={
            r["id"]: r["outcome"] for r in rows if r["outcome"] not in ("correct", "refused")
        },
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    report = evaluate(sys.argv[1])
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if "--save" in sys.argv:
        name = sys.argv[sys.argv.index("--save") + 1]
        Path(f"reports/challenge-{name}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    if "--gate" in sys.argv:
        name = sys.argv[sys.argv.index("--gate") + 1]
        floor = json.loads(Path(f"reports/challenge-{name}.json").read_text(encoding="utf-8"))
        # One question of slack: quantized models round differently on other processors
        slack = 1.01 / report["answerable"]
        if report["answer_accuracy"] < floor["answer_accuracy"] - slack:
            raise SystemExit("Fewer correct answers than the recorded release")
        if report["wrong_answer_rate"] > floor["wrong_answer_rate"] + 1.01 / report["n"]:
            raise SystemExit("More wrong answers than the recorded release")
