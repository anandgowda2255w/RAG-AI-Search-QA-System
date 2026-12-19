"""The steps the agent can take. Each returns the parts of the state it changed."""

from ..guardrails.grounding import is_grounded
from ..guardrails.questions import check_question, is_injection
from ..guardrails.redaction import redact
from ..models import chat, reranker
from ..models.client import LLMError
from ..retrieval.hybrid import hybrid
from .prompts import ANSWER, JUDGE, NOT_FOUND, PLAN
from .state import Claim, State

CONTEXT_CHUNKS = 5


def plan(state: State) -> State:
    if reason := check_question(state["question"]):
        return {"answer": reason}
    question = redact(state["question"])
    history = "\n".join(f"Q: {q}\nA: {a}" for q, a in state.get("history", [])[-3:])
    try:
        reply, _ = chat.ask_json(
            PLAN,
            f"Earlier conversation:\n{history or '(none)'}\n\nLatest question: {question}",
        )
        queries = [
            q for q in reply.get("queries") or [] if isinstance(q, str) and q.strip()
        ][:3]
        if history and isinstance(reply.get("question"), str):
            question = reply["question"]
    except LLMError:
        queries = []
    return {
        "question": question,
        "queries": list(dict.fromkeys([question, *queries])),
        "rounds": 0,
    }


def retrieve(store, state: State) -> State:
    found = hybrid(store, state["queries"])
    safe = [c for c in found if not is_injection(c.text)]
    order = (
        reranker.rerank(state["question"], [c.text for c in safe])
        if len(safe) > 1
        else range(len(safe))
    )
    return {
        "sources": [safe[i] for i in order][:CONTEXT_CHUNKS],
        "hidden": len(found) - len(safe),
        "rounds": state["rounds"] + 1,
    }


def answer(state: State) -> State:
    sources = state["sources"]
    if not sources:
        return {"draft": [], "missing": ""}
    context = "\n\n".join(
        f"[{i}] ({s.document}, page {s.page})\n{s.text}"
        for i, s in enumerate(sources, 1)
    )
    reply, provider = chat.ask_json(
        ANSWER, f"Sources:\n{context}\n\nQuestion: {state['question']}"
    )
    draft = []
    for c in reply.get("claims") or []:
        number = c.get("source") if isinstance(c, dict) else None
        if isinstance(number, int) and 1 <= number <= len(sources) and c.get("text"):
            draft.append(
                Claim(
                    text=str(c["text"]),
                    quote=str(c.get("quote", "")),
                    source=sources[number - 1],
                )
            )
    return {
        "draft": draft,
        "missing": str(reply.get("missing") or ""),
        "provider": provider,
    }


def verify(state: State) -> State:
    """Drop every claim that fails the checks against its source or the second model check."""
    claims = [
        c
        for c in state["draft"]
        if is_grounded(c["text"], c["quote"], c["source"].text, state["question"])
    ]
    if claims:
        listing = "\n\n".join(
            f"[{i}] Claim: {c['text']}\nEvidence: {c['source'].text}"
            for i, c in enumerate(claims, 1)
        )
        reply, _ = chat.ask_json(JUDGE, f"Question: {state['question']}\n\n{listing}")
        checks = reply.get("checks")
        # Without exactly one verdict per claim, nothing can be trusted
        if not isinstance(checks, list) or len(checks) != len(claims):
            checks = []
        claims = [
            c
            for c, check in zip(claims, checks)
            if isinstance(check, dict)
            and check.get("stated") is True
            and check.get("relevant") is True
        ]
    previous = state.get("claims", [])
    return {"claims": previous + [c for c in claims if c not in previous]}


def search_again(state: State) -> State:
    return {
        "queries": [redact(state["missing"])]
        if not check_question(state["missing"])
        else [state["question"]]
    }


def finish(state: State) -> State:
    if state["claims"]:
        return {"answer": redact(" ".join(c["text"] for c in state["claims"]))}
    japanese = any("\u3040" <= ch <= "\u30ff" for ch in state["question"])
    return {"answer": NOT_FOUND["ja" if japanese else "en"]}
