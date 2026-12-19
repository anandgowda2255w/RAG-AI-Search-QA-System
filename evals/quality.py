"""Offline release gate, independent of credentials, model availability and cache."""

import json, sys, time
from pathlib import Path
from .bench import corpus, score, baseline, load
from rag.service import excerpt
from rag.retrieval.strategies import lexical
from rag.guardrails.questions import check_question
from rag.guardrails.grounding import normalize
from rag.demo import Demo


def answer(chunks, q):
    if check_question(q):
        return dict(answer="Refused", claims=[])
    return excerpt(chunks, q)


def evaluate(split):
    chunks = corpus()
    rows = [q for q in load() if q["split"] == split]
    result = {
        "original": baseline(rows),
        "graph": score(rows, lambda q: lexical(q, chunks, mode="graph")),
    }
    times = []
    claims = quoted = supported = correct = refused = false_refusal = negative = 0
    errors = []
    for x in rows:
        start = time.perf_counter()
        state = answer(chunks, x["question"])
        times.append(time.perf_counter() - start)
        ev = {(e["document"], normalize(e["quote"])) for e in x["evidence"]}
        found = set()
        for c in state["claims"]:
            claims += 1
            source = c["source"]
            quoted += int(c["quote"] in source.text and c["text"] == c["quote"])
            pair = (source.document, normalize(c["quote"]))
            found.add(pair)
            supported += int(pair in ev)
        if not ev:
            negative += 1
            refused += int(not found)
        else:
            false_refusal += int(not found)
            correct += int(found == ev)
        if found != ev:
            errors.append(x["id"])
    result.update(
        n=len(rows),
        negative=negative,
        correct_answers=correct,
        refused=refused,
        false_refusals=false_refusal,
        claims=claims,
        quoted=quoted,
        supported=supported,
        refusal_accuracy=refused / negative,
        faithfulness_proxy=supported / max(1, claims),
        p95_ms=sorted(times)[int(0.95 * len(times)) - 1] * 1000,
        errors=errors,
    )
    return result


if __name__ == "__main__":
    gate = "--gate" in sys.argv
    split = "dev" if gate else sys.argv[1]
    out = evaluate(split)
    print(out)
    p = Path(f"reports/quality-{split}.json")
    if gate:
        floor = json.loads(p.read_text())
        for key in ["recall5", "mrr5"]:
            if out["graph"][key] < floor["graph"][key]:
                raise SystemExit(key + " dropped")
        for key in ["correct_answers", "refusal_accuracy", "faithfulness_proxy"]:
            if out[key] < floor[key]:
                raise SystemExit(key + " dropped")
    else:
        p.write_text(json.dumps(out, indent=2))
