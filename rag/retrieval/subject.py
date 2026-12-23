"""Is a sentence about the thing that was asked?

"Travel claims must be submitted within 30 days" is a deadline, but not the one for parental leave.
Everything here is word matching: it knows no synonyms beyond the few listed, so an unusual wording
is refused rather than answered from the wrong policy.
"""

import math
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

COVERAGE = 0.6  # share of the subject, weighted by rarity, that must be found

# Words that say what kind of answer is wanted, or nothing at all, but not about which subject
GENERIC_EN = """
a about after again all also am an and any are as at be been before being by can could did do does
each either else ever every for from get give given had has have how i if in into is it its just
kindly know let long many may me might much must my need no not of on once one only or our out per
please shall she he should so some soon such take tell than that the their them then there these
they this those to under until up us use was we were what when where which who whom whose why will
with within would you your
answer application apply approval approve approver attach allow allowed amount ask birth birthday business
calendar cap ceo claim company contact cost current date day deadline department document due email employee
exception exceed fee file filing form guideline hour information latest limit list manager
maximum minimum money month monthly much name number office official owner pay people person phone policy price
procedure process receive reference request require requirement responsible rule send staff
submission submit subsidy team telephone time week work_day yen handle happen event
""".split()
GENERIC_JA = """
申請窓口 申請期限 申請方法 申請者 申請書 申請 提出期限 提出先 提出 期限 締切 締め切り 窓口 担当者 担当部署 担当 部署
例外申請 例外 承認者 承認 月額 年額 補助上限 補助金 補助 上限額 上限 下限 金額 費用 料金 円 何日以内 何日間 何日 何円
何時間 何時 何人 何 以内 日以内 日数 期間 電話番号 番号 連絡先 住所 生年月日 氏名 名前 規程 規定 規則 手続 手順 方法
必要書類 必要 書類 社員 従業員 会社 当社 教 誰 場合 可能 対象者 対象 内容 詳細 情報 記録 記入 保管 日 月 年 時間 人
責任者 部長 課長 個人 質問 回答 確認 最新 現在 後 前 中
""".split()
SAME = {"yearly": "annual", "vacation": "leave", "holiday": "leave", "出張費": "旅費", "宿泊料金": "宿泊費"}

CJK = "\u3400-\u9fff々"
KATAKANA = "\u30a1-\u30faー"
JA_NOISE = re.compile("|".join(sorted(map(re.escape, GENERIC_JA), key=len, reverse=True)))
REFERENCE = re.compile(r"\b[A-Z]{2,10}-\d{2,8}\b")


def stem(word: str) -> str:
    for ending, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("s", "")):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word.endswith("ss"):
            return word[: -len(ending)] + replacement
    return word


IGNORED = {stem(w) for w in GENERIC_EN} | set(GENERIC_EN)


@lru_cache(maxsize=50_000)
def words(text: str) -> frozenset[str]:
    """The words that name a subject: English stems, and pairs of characters for Japanese."""
    text = unicodedata.normalize("NFKC", REFERENCE.sub(" ", text)).lower()
    for old, new in SAME.items():
        text = text.replace(old, new)
    found = {stem(w) for w in re.findall(r"[a-z][a-z0-9]+", text)} - IGNORED
    for run in re.findall(f"[{CJK}]+|[{KATAKANA}]{{2,}}", text):
        for part in JA_NOISE.split(run) if re.match(f"[{CJK}]", run) else [run]:
            found |= {part[i : i + 2] for i in range(len(part) - 1)}
    return frozenset(found)


def other_kind(question: str, sentence: str, around: str = "") -> tuple[str, str] | None:
    """The phrases asked and said when they name one thing with two qualifiers, such as parental and annual leave.

    To an embedding those are close. To the person asking they are different policies. ``around`` is the heading,
    which may carry the qualifier when the sentence only says "the leave".
    """
    known = words(f"{around} {sentence}")
    said = pairs(sentence)
    for qualifier, thing, phrase in pairs(question):
        if qualifier in known:
            continue
        for other, same, said_phrase in said:
            if same == thing:
                return phrase, said_phrase
    # Four characters are usually two words in Japanese: 介護休業 is nursing-care leave, 育児休業 childcare leave
    text = unicodedata.normalize("NFKC", f"{around} {sentence}")
    for run in re.findall(f"[{CJK}]+", unicodedata.normalize("NFKC", question)):
        if len(run) != 4 or JA_NOISE.search(run) or run[:2] in text:
            continue
        other = re.search(f"([{CJK}]{{2}}|日帰り|宿泊を伴う){run[2:]}", sentence)
        if other and not JA_NOISE.search(other[1]):
            return run, other[0]
    return None


def pairs(text: str) -> list[tuple[str, str, str]]:
    """(stem, stem, phrase) for neighbouring English words that both carry meaning. Punctuation separates them."""
    text = unicodedata.normalize("NFKC", text).lower()
    for old, new in SAME.items():
        text = text.replace(old, new)
    found = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text)
    result = []
    for first, second in zip(found, found[1:]):
        a, b = stem(first), stem(second)
        if first[0].isascii() and first[0].isalnum() and second[0].isascii() and second[0].isalnum():
            if a not in IGNORED and b not in IGNORED:
                result.append((a, b, f"{first} {second}"))
    return result


def heading(line: str) -> bool:
    return line.lstrip().startswith("#")


def title(text: str) -> str:
    """The first line when it reads like a title."""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first if heading(first) or len(first) <= 80 and not re.search(r"[.。!?！？]$", first) else ""


class Subject:
    """Decides which sentences of a library may answer one question."""

    def __init__(self, question: str, chunks):
        self.wanted = words(question)
        self.titles: dict[str, str] = {}
        references = defaultdict(set)
        texts = defaultdict(set)
        for c in chunks:
            self.titles.setdefault(c.document, f"{c.document.rsplit('.', 1)[0]} {title(c.text)}")
            texts[c.document] |= words(c.text)
            for ref in REFERENCE.findall(c.text):
                references[ref].add(c.document)
        # A workflow number shared by a few documents ties them to one subject
        self.linked = defaultdict(set)
        for documents in references.values():
            if 1 < len(documents) <= 10:
                for d in documents:
                    self.linked[d] |= documents - {d}
        count = len(texts)
        self.weight = {
            w: math.log(1 + (count + 1) / (sum(w in t for t in texts.values()) + 0.5))
            for w in self.wanted
        }

    def covered(self, *texts: str) -> bool:
        found = set().union(*(words(t) for t in texts))
        total = sum(self.weight.values())
        return sum(self.weight[w] for w in self.wanted & found) >= COVERAGE * total

    def named_by(self, sentence: str, before: str) -> bool:
        """The sentence and its heading name the subject together, each perhaps only half of it."""
        headings = [line for line in before.splitlines() if heading(line)][-1:]
        return bool(self.wanted & words(sentence)) and self.covered(sentence, *headings)

    def matches(self, chunk, sentence: str, before: str) -> bool:
        """``before`` is the text of the chunk ahead of the sentence."""
        if not self.wanted or self.covered(sentence):
            return True
        headings = [line for line in before.splitlines() if heading(line)][-1:]
        about = [self.titles.get(chunk.document, ""), *headings]
        if self.covered(sentence, *about):
            return True
        if any(self.covered(self.titles.get(d, "")) for d in self.linked[chunk.document]):
            return True
        # "Requests are due within 10 days" names no subject, so it continues the paragraph
        paragraph = re.split(r"\n\s*\n", before)[-1]
        return not words(sentence) and self.covered(paragraph)
