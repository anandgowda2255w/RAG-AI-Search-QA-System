"""Which version of a document applies today.

Two documents are versions of each other when they share a title and carry different dates of effect.
"""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .subject import title

MONTHS = "january february march april may june july august september october november december".split()
MONTH = "|".join(m[:3] + "[a-z]*" for m in MONTHS)
ISO = r"(?P<y>20\d\d)[-/.年]\s?(?P<m>\d{1,2})[-/.月]\s?(?P<d>\d{1,2})日?"
ERA = r"令和(?P<era>\d{1,2}|元)年(?P<em>\d{1,2})月(?P<ed>\d{1,2})日"
WORDS = rf"(?P<wd>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<wm>{MONTH})\s+(?P<wy>20\d\d)|(?P<am>{MONTH})\s+(?P<ad>\d{{1,2}}),?\s+(?P<ay>20\d\d)"
EFFECT = re.compile(
    r"(?:effective(?:\s+(?:from|date))?|in force(?:\s+from)?|applies from|valid from|施行日?|適用(?:開始)?日?|発効日?|改定日?|改訂日?)"
    rf"\s*[:：]?\s*(?:{ISO}|{ERA}|{WORDS})",
    re.IGNORECASE,
)
# Words that mark a version and not a subject
VERSION_WORDS = re.compile(r"(?i)\(.*?\)|（.*?）|\bv(?:ersion|er|\.)?\s*\d[\d.]*|第\d+版|改[定訂]版?|旧版?|新版?|\b(?:old|new|draft|final)\b|20\d\d年?度?")


@dataclass(frozen=True)
class Version:
    document: str
    effective: date
    newer: str | None = None  # the document that applies instead


def effective_date(text: str) -> date | None:
    found = EFFECT.search(unicodedata.normalize("NFKC", text)[:2000])
    if not found:
        return None
    g = found.groupdict()
    try:
        if g["y"]:
            return date(int(g["y"]), int(g["m"]), int(g["d"]))
        if g["era"]:
            return date(2018 + (1 if g["era"] == "元" else int(g["era"])), int(g["em"]), int(g["ed"]))
        month, day, year = (g["wm"], g["wd"], g["wy"]) if g["wy"] else (g["am"], g["ad"], g["ay"])
        number = next(i for i, m in enumerate(MONTHS, 1) if m.startswith(month[:3].lower()))
        return date(int(year), number, int(day))
    except ValueError:
        return None


def versions(chunks, today: date | None = None) -> dict[str, Version]:
    """{document: its version} for every document that has a dated sibling."""
    today = today or date.today()
    first = {}
    for c in chunks:
        first.setdefault(c.document, c.text)
    families = defaultdict(list)
    for document, text in first.items():
        effective, name = effective_date(text), title(text)
        name = re.sub(r"[\W_]+", "", VERSION_WORDS.sub(" ", unicodedata.normalize("NFKC", name))).lower()
        if effective and name:
            families[name].append((effective, document))
    result = {}
    for family in families.values():
        if len(family) < 2:
            continue
        in_force = [v for v in family if v[0] <= today] or [min(family)]
        current = max(in_force)
        for effective, document in family:
            result[document] = Version(document, effective, None if document == current[1] else current[1])
    return result


def asks_for_old(question: str, chunk_versions: dict[str, Version]) -> set[str]:
    """Documents a question names by year, such as "What was the limit in 2023?"."""
    years = {int(y) for y in re.findall(r"20\d\d", unicodedata.normalize("NFKC", question))}
    return {d for d, v in chunk_versions.items() if v.effective.year in years}
