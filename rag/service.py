"""Verified answers, guarded public routing, bounded cache and metadata-only traces."""

from collections import OrderedDict, deque
import copy, hashlib, json, re, time, unicodedata
from threading import RLock
from . import agent
from .config import env
from .demo import Demo, questions
from .guardrails.questions import check_question
from .guardrails.redaction import redact
from .guardrails.grounding import is_cjk
from .agent.prompts import NOT_FOUND, PART_NOT_FOUND
from .retrieval.extract import extract, nearest_in, use_models
from .models import client
from .models.providers import providers

cache = OrderedDict()
traces = deque(maxlen=500)
lock = RLock()


def canonical(q):
    s = unicodedata.normalize("NFKC", q).lower().strip().rstrip("?。")
    for a, b in [
        ("how much is", "what is"),
        ("yearly", "annual"),
        ("宿泊料金", "宿泊費"),
        ("上限額", "上限"),
        ("いくらでしょうか", "いくらですか"),
    ]:
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s)


def excerpt(chunks, q, nearest=None):
    """Return actual sentences, never a generated explanation."""
    found = extract(q, chunks, nearest)
    lang = "ja" if is_cjk(q) else "en"
    answer = " ".join(c["text"] for c in found.claims) or NOT_FOUND[lang]
    if found.claims and found.unsupported:
        answer += " " + PART_NOT_FOUND[lang].format("; ".join(found.unsupported))
    return dict(
        claims=found.claims,
        sources=found.sources,
        unsupported=found.unsupported,
        superseded=found.superseded,
        answer=answer,
        provider="Extractive · local models" if found.used_models else "Extractive",
        rounds=1,
    )


def price(calls):
    total = 0
    for c in calls:
        if not c["remote"]:
            continue
        try:
            total += sum(
                c[k] * float(env(k.upper() + "_JPY_PER_MILLION")) / 1e6
                for k in ("input", "output")
            )
        except (TypeError, ValueError):
            return None
    return total


def run(store, question, history=()):
    started = time.perf_counter()
    blocked = check_question(question)
    q = redact(question)
    history = [(redact(a), redact(b)) for a, b in history[-3:]]
    public = isinstance(store, Demo) and q in questions() and not blocked
    scope = client.remote.set(public)
    calls = []
    log = client.usage.set(calls)
    try:
        chunks = [] if blocked else store.chunks()
        rev = hashlib.sha256(
            repr([(c.document, c.id, c.page, c.text) for c in chunks]).encode()
        ).hexdigest()
        key = (
            store,
            rev,
            canonical(q),
            public,
            tuple((p.url, p.model) for p in providers()),
            env("SEARCH_MODE"),
            use_models(),
        )
        can_cache = (
            not blocked and not history and env("ENABLE_SEMANTIC_CACHE", "1") == "1"
        )
        with lock:
            state = copy.deepcopy(cache.get(key)) if can_cache else None
        hit = state is not None
        stages = {}
        if blocked:
            state = dict(answer=blocked, claims=[], provider="guard")
        if not state:
            configured = providers()
            use_model = any(
                client.local(p.url)
                and (env("USE_LOCAL_LLM") == "1" or env("LLM_BASE_URL"))
                or public
                and not client.local(p.url)
                for p in configured
            )
            if use_model:
                last = time.perf_counter()
                try:
                    for node, current in agent.run(store, q, [] if public else history):
                        state = current
                        stages[node] = round(
                            stages.get(node, 0) + 1000 * (time.perf_counter() - last), 2
                        )
                        last = time.perf_counter()
                        yield node, current
                except (client.LLMError, ValueError, TypeError, KeyError, OSError):
                    state = None
                    stages["fallback"] = True
            if not state:
                state = excerpt(chunks, q, nearest_in(store))
            if can_cache and state.get("claims") and not stages.get("fallback"):
                with lock:
                    cache[key] = copy.deepcopy(state)
                    if len(cache) > 128:
                        cache.popitem(last=False)
        trace = dict(
            ms=round(1000 * (time.perf_counter() - started), 2),
            cache=hit,
            model=state.get("provider", "refusal"),
            rounds=state.get("rounds", 0),
            stages=stages,
            calls=calls,
            cost_jpy=price(calls),
            claims=len(state.get("claims", [])),
        )
        with lock:
            traces.append((store, trace))
        yield "done", {**state, "trace": trace}
    finally:
        client.remote.reset(scope)
        client.usage.reset(log)
