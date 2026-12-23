"""Word-based answers: fast, exact and the same every time. No model is needed.

They work best on policies with set phrases and shared workflow numbers. evidence.py takes over for other wording.
"""

import re

from ..config import env
from ..guardrails.grounding import is_cjk
from ..guardrails.redaction import redact
from .keyword import tokens
from .strategies import lexical
from .subject import Subject


def answer(q, safe):
    """(claims, ranked passages). No claims when the wording gives no reliable match."""
    hits = lexical(q, safe, k=5, mode=env("EXCERPT_SEARCH", "graph"))
    claims = []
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
    return claims, hits
