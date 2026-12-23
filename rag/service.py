"""Verified answers, guarded public routing, bounded cache and metadata-only traces."""

from collections import OrderedDict, deque
import copy, hashlib, json, re, time, unicodedata
from threading import RLock
from . import agent
from .config import env
from .demo import Demo, questions
from .guardrails.questions import check_question, is_injection
from .guardrails.redaction import redact
from .guardrails.grounding import is_cjk
from .agent.prompts import NOT_FOUND
from .retrieval.strategies import lexical
from .retrieval.keyword import tokens
from .retrieval.subject import Subject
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


def excerpt(chunks, q):
    """Return actual sentences, never a generated explanation."""
    safe = [c for c in chunks if not is_injection(c.text)]
    hits = lexical(q, safe, k=5, mode=env("EXCERPT_SEARCH", "graph"))
    claims = []
    lang = "ja" if is_cjk(q) else "en"
    # Require intent-specific evidence for common policy questions.
    intents = []
    for match, signal in [
        (r"締切|提出期限|何日|deadline|how many days.*submit", r"within|以内"),
        (r"approves|承認者", r"approver|承認します"),
        (r"窓口|which team", r"窓口|handles"),
        (r"subsidy|補助上限", r"月額|subsidy"),
        (r"電話番号|phone number", r"電話番号|phone number"),
        (r"生年月日|birth date", r"生年月日|birth date"),
    ]:
        if re.search(match, q, re.I):
            intents.append(signal)
    terms = set(tokens(q)) - set(
        "the how what many is a do i in are who for to of and an my get".split()
    )
    if not terms or re.search(
        r"それは|どちら|what about that|which .*?(application|option)\?", q, re.I
    ):
        hits = []
    subject = Subject(q, safe)
    for intent in intents or [None]:
        candidates = []
        for pos, c in enumerate(hits[:5]):
            end = 0
            for line in re.split(r"\n|(?<=[.!?])\s+|(?<=[。！？])", c.text):
                start = c.text.index(line, end)
                end = start + len(line)
                if (
                    not line
                    or line.startswith("#")
                    or (intent and not re.search(intent, line, re.I))
                ):
                    continue
                if not subject.matches(c, line, c.text[:start]):
                    continue
                common = len(terms.intersection(tokens(line)))
                if (
                    not intent
                    and common < max(1, len(terms) * 0.32)
                    and not subject.named_by(line, c.text[:start])
                ):
                    continue
                candidates.append(
                    (common + int(is_cjk(line) == is_cjk(q)) * 0.2 - pos * 0.1, line, c)
                )
        if candidates:
            _, line, c = max(candidates, key=lambda t: t[0])
            claims.append(dict(text=redact(line), quote=line, source=c))
    if len(claims) < len(intents):
        claims = []
    return dict(
        claims=claims,
        sources=hits,
        answer=" ".join(c["text"] for c in claims) or NOT_FOUND[lang],
        provider="Extractive",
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
                state = excerpt(chunks, q)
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
