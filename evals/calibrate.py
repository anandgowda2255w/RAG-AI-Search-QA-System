"""Learn how to combine the relevance signals: python -m evals.calibrate

Reads only development questions, from the challenge set and from the original benchmark. A logistic model with few
weights and strong regularisation is fitted to "is this sentence the expected evidence?". The threshold is then
chosen with topics held out in turn, so each question is judged by weights that never saw its topic. A wrong answer
costs three times a refusal.
"""

import json
from collections import Counter

import numpy as np

from rag.guardrails.questions import check_question
from rag.retrieval import evidence, rules
from rag.retrieval.extract import POINTS_BACK, parts
from rag.retrieval.versions import versions

from . import bench, challenge

COST_WRONG, RIDGE = 3, 0.3


def questions():
    """(topic, case, library) for every development question."""
    library = challenge.corpus()
    for case in challenge.load("dev"):
        yield case["topic"], case, library
    library = bench.corpus()
    for case in bench.load():
        if case["split"] == "dev":
            yield f"bench-{case['group']}", case, library


def fit(rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Newton steps for ridge logistic regression, with the rare positives weighted up."""
    weights = np.zeros(rows.shape[1])
    balance = np.where(labels == 1, max(1.0, (labels == 0).sum() / max(1, (labels == 1).sum()) / 3), 1.0)
    penalty = RIDGE * np.eye(rows.shape[1])
    penalty[0, 0] = 1e-6
    for _ in range(50):
        p = evidence.probability(rows, weights)
        gradient = rows.T @ (balance * (labels - p)) - penalty @ weights
        curvature = (rows * (balance * p * (1 - p))[:, None]).T @ rows + penalty
        step = np.linalg.solve(curvature, gradient)
        weights += step
        if np.abs(step).max() < 1e-8:
            break
    return weights


def main():
    data = []
    for topic, case, library in questions():
        if check_question(case["question"]) or POINTS_BACK.search(case["question"]):
            continue
        known = versions(library)
        current = [c for c in library if not (known.get(c.document) and known[c.document].newer)]
        # The original benchmark is mostly answered by rules.py. This model only sees what they leave open
        if topic.startswith("bench") and rules.answer(case["question"], current)[0]:
            continue
        # Halves of a double question can't be told apart in the labels, so they only take part in the test
        if len(parts(case["question"])) > 1:
            continue
        _, units, table = evidence.candidates(case["question"], current)
        labels = np.array([
            any(challenge.matches({"quote": u.text, "source": u.chunk}, e) for e in case["evidence"]) for u in units
        ], dtype=float)
        if len(table):
            data.append((topic, table, labels))
    print(len(data), "questions,", sum(len(d[1]) for d in data), "sentences,", int(sum(d[2].sum() for d in data)), "positive")

    held_out = []
    for topic in dict.fromkeys(d[0] for d in data):
        seen = [d for d in data if d[0] != topic]
        weights = fit(np.vstack([d[1] for d in seen]), np.concatenate([d[2] for d in seen]))
        for _, table, labels in (d for d in data if d[0] == topic):
            chance = evidence.probability(table, weights)
            best = int(chance.argmax())
            held_out.append((float(chance[best]), bool(labels[best]), bool(labels.any())))

    def value(threshold):
        outcome = Counter("right" if ok else "wrong" for p, ok, _ in held_out if p >= threshold)
        return outcome["right"] - COST_WRONG * outcome["wrong"], outcome

    grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.01)]
    best = max(value(t)[0] for t in grid)
    good = [t for t in grid if value(t)[0] == best]
    threshold = good[len(good) // 2]  # the middle of the best range, not its edge
    print("threshold", threshold, "range", good[0], good[-1], dict(value(threshold)[1]), "answerable", sum(a for *_, a in held_out))
    weights = fit(np.vstack([d[1] for d in data]), np.concatenate([d[2] for d in data]))
    print(dict(zip(evidence.FEATURES, weights.round(3))))
    evidence.WEIGHTS.write_text(json.dumps(dict(
        note="Written by python -m evals.calibrate from development questions only",
        features=evidence.FEATURES, weights=[round(float(w), 4) for w in weights], threshold=threshold,
    ), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
