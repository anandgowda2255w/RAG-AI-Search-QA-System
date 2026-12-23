"""Find the sentence that answers a question by meaning, or decide that none does.

1. Find passages by words (BM25) and by meaning (local embeddings), merged with reciprocal rank fusion.
2. Score their sentences with a few signals, combined by a small logistic model.
3. Quote the best sentence when its score is high enough. Otherwise refuse.

The weights come from evals/calibrate.py, which only reads development questions.
"""

import json
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from ..guardrails.grounding import is_cjk
from ..guardrails.questions import is_injection
from ..guardrails.redaction import redact
from ..ingestion.chunk import Chunk
from ..models import local
from .hybrid import fuse
from .keyword import bm25
from .strategies import edges
from .subject import heading, other_kind, title

PASSAGES, SENTENCES = 12, 12  # how much each stage hands to the next
# Up to this many passages, every sentence is compared by meaning. Beyond it, whole passages are, with the vectors
# stored at upload, because one passage often mixes several subjects.
SMALL_LIBRARY = 100
FEATURES = ("bias", "cross", "dense", "other_language", "cross_lead", "dense_lead")
# Some things are either in a sentence or not. A sentence about the right team is no answer to "What is its phone
# number?", and how long a leave lasts is no deadline, however close the meaning.
DETAILS = [
    (r"deadline|\bby when\b|期限|締切|締め切り", r"\bwithin\b|\bbefore\b|\bby\b|\buntil\b|no later|deadline|\bdue\b|以内|まで|前に|期限|締"),
    (r"phone|telephone|\bfax\b|電話|ファックス", r"\d{2,4}-\d{2,4}|\d{4,}|extension|内線"),
    (r"birth ?da(?:y|te)|date of birth|生年月日|誕生日", r"\d{4}|\d{1,2}月\d{1,2}日"),
    (r"e-?mail address|メールアドレス", r"@"),
    (r"\b(?:url|website|web address)\b|ウェブサイト", r"https?://|www\.|\.(?:com|jp|org)\b"),
]
WEIGHTS = Path(__file__).with_name("evidence_weights.json")


@dataclass
class Unit:
    """One sentence and what surrounds it."""

    chunk: Chunk
    text: str
    section: str

    @property
    def described(self) -> str:
        return f"{self.section}: {self.text}" if self.section else self.text


def sentences(chunk: Chunk) -> list[Unit]:
    units = []
    section = title(chunk.text) or chunk.document.rsplit(".", 1)[0]
    for line in re.split(r"\n|(?<=[.!?])\s+|(?<=[。！？])", chunk.text):
        line = line.strip()
        if not line:
            continue
        if heading(line):
            section = line.lstrip("# ").strip()
        elif not is_injection(line):
            units.append(Unit(chunk, line, section))
    return units


def distinct(units) -> list[Unit]:
    """Boilerplate repeated in many documents counts once, or it would crowd out everything else."""
    first = {}
    for u in units:
        first.setdefault(u.described, u)
    return list(first.values())


class Vectors:
    """Embeddings already made, by text. Shared by all requests of this process."""

    def __init__(self, size=20_000):
        self.size, self.kept, self.lock = size, OrderedDict(), Lock()

    def __call__(self, texts: list[str]) -> np.ndarray:
        with self.lock:
            known = {t: self.kept[t] for t in texts if t in self.kept}
        missing = [t for t in dict.fromkeys(texts) if t not in known]
        if missing:
            known.update(zip(missing, local.encode(missing)))
            with self.lock:
                for t in missing:
                    self.kept[t] = known[t]
                while len(self.kept) > self.size:
                    self.kept.popitem(last=False)
        return np.stack([known[t] for t in texts])


vectors = Vectors()


# Clear synonyms score 0.2 to 3.5 (missing/lost laptop, broken/damaged laptop), other kinds -1.3 to -5.9
# (bicycle/car parking, parental/annual leave)
SYNONYM = 0.0


def available() -> bool:
    return local.installed("embed") and local.installed("rank") and WEIGHTS.is_file()


@lru_cache(maxsize=1)
def model() -> dict:
    return json.loads(WEIGHTS.read_text(encoding="utf-8"))


def passages(question: str, query: np.ndarray, chunks: list[Chunk], nearest=None) -> list[Chunk]:
    """The passages worth reading closely, best first."""
    by_id = {c.id: c for c in chunks}
    rankings = [bm25(question, chunks, 2 * PASSAGES)]
    if len(chunks) <= SMALL_LIBRARY:
        units = distinct(u for c in chunks for u in sentences(c))
        close = vectors([u.described for u in units]) @ query if units else []
        ranked = dict.fromkeys(units[i].chunk.id for i in np.argsort(-np.asarray(close)))
        rankings.append(list(ranked)[: 2 * PASSAGES])
    elif nearest:
        rankings.append([i for i in nearest(query, 2 * PASSAGES) if i in by_id])
    ranked = [by_id[i] for i in fuse(rankings)]
    best = ranked[:PASSAGES]
    # A workflow number shared by a few documents ties them to one subject
    links = edges(chunks)
    names = {c.document for c in best[: PASSAGES // 2]}
    partners = {n for group in links.values() if names & set(group) for n in group} - {c.document for c in best}
    return best + [c for c in chunks if c.document in partners][:PASSAGES]


def features(question: str, query: np.ndarray, units: list[Unit]) -> np.ndarray:
    """One row of signals per sentence."""
    if not units:
        return np.zeros((0, len(FEATURES)))
    texts = [u.described for u in units]
    cross = np.tanh(local.encode([(question, t) for t in texts], rank=True) / 6)
    dense = 10 * (vectors(texts) @ query - 0.85)
    other = [float(is_cjk(question) != is_cjk(u.text)) for u in units]
    # How far a sentence stands out from the others. A clear winner is more trustworthy than a close race.
    leads = [[s[i] - np.delete(s, i).max() if len(s) > 1 else 0.0 for i in range(len(s))] for s in (cross, dense)]
    return np.column_stack([np.ones(len(units)), cross, dense, other, *leads])


def has_detail(question: str, sentence: str) -> bool:
    question, sentence = (unicodedata.normalize("NFKC", t) for t in (question, sentence))
    return all(
        re.search(has, sentence, re.IGNORECASE) for asks, has in DETAILS if re.search(asks, question, re.IGNORECASE)
    )


def candidates(question: str, chunks: list[Chunk], nearest=None):
    """(passages, their most promising sentences, the signals of those)."""
    query = local.encode([question], query=True)[0]
    found = passages(question, query, chunks, nearest)
    units = distinct(u for c in found for u in sentences(c) if has_detail(question, u.text))
    if not units:
        return found, [], features(question, query, [])
    order = np.argsort(-(vectors([u.described for u in units]) @ query))
    keyword = bm25(question, [Chunk(u.described, id=i) for i, u in enumerate(units)], SENTENCES // 2)
    chosen = list(dict.fromkeys([*order[:SENTENCES].tolist(), *keyword]))
    units = [units[i] for i in chosen]
    return found, units, features(question, query, units)


def probability(table: np.ndarray, weights) -> np.ndarray:
    return 1 / (1 + np.exp(-(table @ np.asarray(weights))))


def different_thing(question: str, unit: Unit) -> bool:
    """True for annual leave when parental leave was asked for, but not for a lost laptop instead of a missing one."""
    phrases = other_kind(question, unit.text, unit.section)
    if not phrases:
        return False
    # The cross-encoder knows English synonyms. It also calls 海外出張 and 国内出張 the same, so Japanese stays strict
    return is_cjk(phrases[0]) or float(local.encode([phrases], rank=True)[0]) < SYNONYM


def find(question: str, chunks: list[Chunk], nearest=None, settings: dict | None = None):
    """(the claim that answers this question or None, the passages considered)."""
    settings = settings or model()
    found, units, table = candidates(question, chunks, nearest)
    if not units:
        return None, found
    chance = probability(table, settings["weights"])
    best = int(chance.argmax())
    unit = units[best]
    # The runner-up is no substitute: when the closest sentence is about another policy, nothing here fits
    if chance[best] < settings["threshold"] or different_thing(question, unit):
        return None, found
    return dict(text=redact(unit.text), quote=unit.text, source=unit.chunk, section=unit.section,
                relevance=round(float(chance[best]), 3)), found
