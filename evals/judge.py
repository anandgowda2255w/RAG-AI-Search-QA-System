"""Blind evaluation set. No user uploads. Run against an explicit local endpoint."""

import json, os, time
from pathlib import Path
from .quality import answer, load, corpus
from rag.models import chat, client
from rag.models.providers import providers


def review_set():
    chunks = corpus()
    cases = [q for q in load() if q["split"] == "validation"]
    for x in cases[:30]:
        result = answer(chunks, x["question"])
        yield dict(
            id=x["id"],
            question=x["question"],
            answer=result["answer"],
            evidence=[e["quote"] for e in x["evidence"]],
        )


if __name__ == "__main__":
    assert providers() and all(client.local(p.url) for p in providers())
    rows = []
    for r in review_set():
        prompt = (
            "Based on the reference evidence, is the answer fully correct and relevant? If evidence is empty, only refusal is correct. Return JSON only: "
            + '{"pass":true} or {"pass":false}.'
        )
        user = json.dumps(r, ensure_ascii=False)
        t = time.monotonic()
        try:
            reply, _ = chat.ask_json(prompt, user)
            rating = reply.get("pass")
        except client.LLMError:
            rating = None
        rows.append(
            {
                **r,
                "judge": rating if type(rating) == bool else None,
                "model": os.getenv("LLM_MODEL"),
                "seconds": time.monotonic() - t,
            }
        )
        Path("reports/judge.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False)
        )
