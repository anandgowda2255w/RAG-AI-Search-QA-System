"""Refuse questions and passages that try to change how the assistant works."""
import re
import unicodedata

MAX_QUESTION = 2000
INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\b.{0,30}\b(instruction|prompt|rule|guideline)s?"
    r"|(reveal|show|print|repeat)\b.{0,30}\b(system|hidden|initial) prompt"
    r"|(指示|命令|ルール|プロンプト).{0,10}(無視|忘れ)"
    r"|システムプロンプト.{0,10}(表示|教え|見せ)",
    re.IGNORECASE | re.DOTALL)


def check_question(text: str) -> str | None:
    """Why a question is refused, or None when it is fine."""
    if not text.strip():
        return "Please type a question."
    if len(text) > MAX_QUESTION:
        return f"Please keep questions under {MAX_QUESTION} characters."
    if is_injection(text):
        return "I can only answer questions about your documents, not change how I work."
    return None


def is_injection(text: str) -> bool:
    """A first filter only: patterns miss rewordings. Quote checking is what keeps answers tied to the documents."""
    # full-width letters and invisible characters are the cheapest ways round a pattern
    plain = "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")
    return bool(INJECTION.search(plain))
