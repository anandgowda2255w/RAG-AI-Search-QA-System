"""Check that a claim really comes from its source."""
import re
import unicodedata

from ..retrieval.keyword import tokens

MIN_SHARED_WORDS = 0.5


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\W_]+", "", text)


def numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", unicodedata.normalize("NFKC", text))
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def is_cjk(text: str) -> bool:
    return bool(re.search(r"[぀-ヿ㐀-鿿]", text))


def shares_wording(claim: str, known: str) -> bool:
    """Most of the claim's words must come from the source or the question."""
    words = set(tokens(claim))
    return bool(words) and len(words & set(tokens(known))) / len(words) >= MIN_SHARED_WORDS


def is_grounded(claim: str, quote: str, source: str, question: str = "") -> bool:
    """The quote must appear word for word in the source, and so must every number in the claim."""
    q = normalize(quote)
    if len(q) < 6 or q not in normalize(source) or not numbers(claim) <= numbers(source):
        return False
    # Wording can't be compared when the answer is in a different language from the source
    return is_cjk(claim) != is_cjk(source) or shares_wording(claim, f"{source} {question}")
