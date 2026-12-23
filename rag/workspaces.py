"""Resolve operator-provisioned bearer keys to stable library names.

Create a key with: python -m rag.workspaces NAME
"""
import hashlib
import hmac
import json
import re
import secrets

from .config import env

MIN_KEY = 24  # characters; shorter keys can be guessed


def digest(key: str) -> str:
    return "sha256:" + hashlib.sha256(key.encode()).hexdigest()


def configured() -> dict[str, str]:
    """{library name: key hash}. Raises ValueError when RAG_WORKSPACES is unsafe or malformed."""
    try:
        entries = json.loads(env("RAG_WORKSPACES", "{}"))
    except json.JSONDecodeError:
        raise ValueError("RAG_WORKSPACES is not valid JSON") from None
    if not isinstance(entries, dict):
        raise ValueError("RAG_WORKSPACES must be a JSON object")
    result = {}
    for name, secret in entries.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name) or not isinstance(secret, str):
            raise ValueError("Invalid RAG_WORKSPACES configuration")
        if re.fullmatch(r"sha256:[0-9a-f]{64}", secret):
            result[name] = secret
        elif secret.startswith("sha256:") or len(secret) < MIN_KEY or "replace-with" in secret:
            raise ValueError(f"The key for library {name} must be random and at least {MIN_KEY} characters")
        else:
            result[name] = digest(secret)
    if len(set(result.values())) != len(result):
        raise ValueError("Every library needs its own key")
    return result


def workspace_for(key: str) -> str | None:
    found = None
    offered = digest(key or "")
    for name, stored in configured().items():
        if key and hmac.compare_digest(offered, stored):
            found = name
    return found


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2 or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", sys.argv[1]):
        raise SystemExit("Usage: python -m rag.workspaces NAME   (lowercase letters, digits and _)")
    new = secrets.token_urlsafe(32)
    print("Give this key to the library's users. It is not stored anywhere:\n  " + new)
    print("Put this in .env:\n  RAG_WORKSPACES=" + json.dumps({sys.argv[1]: digest(new)}, separators=(",", ":")))
