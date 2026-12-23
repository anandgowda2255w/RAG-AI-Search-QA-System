"""Answer a question with sentences from the documents, part by part, or say what is missing."""

import logging
import re
import unicodedata
from dataclasses import dataclass, field

from ..config import env
from ..guardrails.grounding import is_cjk
from ..guardrails.questions import is_injection
from ..models import local
from . import evidence, rules
from .subject import words
from .versions import asks_for_old, versions

log = logging.getLogger(__name__)

# "What about that for remote work?" names a subject but not what is wanted, so any answer would be a guess
POINTS_BACK = re.compile(
    r"(?:それ|あれ|これ|その件|どちら)(?:は|って)(?:どう\w*)?\s*[?？]*$|^(?:それ|あれ|これ|その件|どちら|どれ)(?:は|って|が)"
    r"|\bwhat about (?:that|it|this)\b",
    re.IGNORECASE,
)
QUESTION_WORD = r"(?:who|when|what|where|which|how|is|are|does|do|can|must|may|will)\b"


@dataclass
class Found:
    claims: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)  # parts of the question without an answer
    superseded: list = field(default_factory=list)  # older versions that were left out
    used_models: bool = False


def parts(question: str) -> list[str]:
    """The separate questions inside one, each complete enough to search with."""
    text = unicodedata.normalize("NFKC", question).strip()
    if is_cjk(text):
        pieces = re.split(r"[、。]\s*(?:また|それと|あと|および|それから)[、]?\s*|[?？。]\s*(?=\S)", text)
        if len(pieces) == 1 and (pair := re.match(r"(.+?の[^、の]{2,12}?)と(.{2,}?)(は[?？]?|を(?:教えて|知りたい).*|[?？])$", text)):
            pieces = [pair[1], pair[2]]
    else:
        pieces = re.split(rf",?\s+and\s+(?={QUESTION_WORD})|\?\s+(?=\S)|;\s+", text, flags=re.IGNORECASE)
    pieces = [p.strip(" 、,") for p in pieces if len(p.strip(" 、,?？")) > 1]
    if len(pieces) < 2:
        return [question]
    # "... and who approves exceptions?" is still about the subject of the first half
    if is_cjk(pieces[0]):
        subject = pieces[0].split("の")[0] + "の" if "の" in pieces[0] else ""
    else:
        found = re.search(r"\b(?:for|of|about|during|to)\s+(?:an?\s+|the\s+)?[\w\s-]+$", pieces[0], re.IGNORECASE)
        subject = f" ({found[0].strip()})" if found else ""
    result = [pieces[0]]
    for piece in pieces[1:]:
        if words(piece) or not subject:
            result.append(piece)
        else:
            result.append(subject + piece if is_cjk(piece) else piece.rstrip("?") + subject + "?")
    return result


def nearest_in(store):
    """Search of the vectors saved at upload, when the library was indexed with the same model."""
    name = local.MODELS["embed"]["repo"]
    if not hasattr(store, "nearest") or name not in store.models():
        return None
    from ..config import DIMENSIONS
    import numpy as np

    return lambda query, k: store.nearest(np.pad(query, (0, DIMENSIONS - len(query))), name, k)


def use_models() -> bool:
    return env("EVIDENCE_MODE", "auto") != "rules" and evidence.available()


def extract(question: str, chunks: list, nearest=None, today=None) -> Found:
    result = Found()
    chunks = [c for c in chunks if not is_injection(c.text)]
    if not chunks or POINTS_BACK.search(question.strip()):
        return result
    known = versions(chunks, today)
    named = asks_for_old(question, known)
    if named:  # asked about one year: the other versions would only confuse
        outdated = {d for d in known if d not in named}
    else:
        outdated = {d for d, v in known.items() if v.newer}
    current = [c for c in chunks if c.document not in outdated]

    asked = parts(question)
    claims, sources = rules.answer(question, current)
    if len(claims) < len(asked):
        claims, models = [], use_models()
        for part in asked:
            quoted, hits = rules.answer(part, current) if len(asked) > 1 else ([], sources)
            if not quoted and models:
                try:
                    best, hits = evidence.find(part, current, nearest)
                    quoted, result.used_models = [best] if best else [], True
                except Exception:  # a broken model file must not take the exact rules down with it
                    log.exception("Local models failed, using word rules only")
                    models = False
            if not quoted:
                result.unsupported.append(part)
            claims += quoted
            sources = [*sources, *hits]

    seen = set()
    for claim in claims:
        key = (claim["quote"], claim["source"].document)
        if key not in seen:
            seen.add(key)
            version = known.get(claim["source"].document)
            result.claims.append({**claim, "effective": version.effective.isoformat() if version else None})
    cited = {c["source"].document for c in result.claims}
    result.superseded = [
        dict(document=d, effective=known[d].effective.isoformat())
        for d in sorted(outdated)
        if known[d].newer in cited
    ]
    # What was quoted first, then what was considered
    ranked = [*(c["source"] for c in result.claims), *sources]
    result.sources = list({(c.document, c.id): c for c in ranked}.values())
    return result
