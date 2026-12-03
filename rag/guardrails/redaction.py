"""Remove card numbers and credentials."""
import re

SECRETS = re.compile(
    r"\b(sk-[\w-]{20,}|gsk_\w{20,}|AIza[\w-]{30,}|gh[pousr]_\w{30,}|AKIA[0-9A-Z]{16})"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)
CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (1 + i % 2)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def redact(text: str) -> str:
    """Remove card numbers and credentials before text is stored or sent to a model."""
    text = SECRETS.sub("[secret removed]", text)
    return CARD.sub(lambda m: "[card removed]" if _luhn(re.sub(r"\D", "", m[0])) else m[0], text)
