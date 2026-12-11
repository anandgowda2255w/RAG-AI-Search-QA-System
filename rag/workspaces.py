"""Resolve operator-provisioned bearer keys to stable library names."""
import hmac
import json
import re

from .config import env


def workspace_for(key: str) -> str | None:
    configured = json.loads(env("RAG_WORKSPACES", "{}"))
    for name, secret in configured.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name) or not isinstance(secret, str) or not secret:
            raise ValueError("Invalid RAG_WORKSPACES configuration")
        if key and hmac.compare_digest(key.encode(), secret.encode()):
            return name
    return None
