"""The HTTP call every provider shares."""
import httpx


class LLMError(Exception):
    """No configured provider could answer."""


def post(url: str, key: str, body: dict, timeout: float = 60) -> dict:
    res = httpx.post(url, json=body, headers={"Authorization": f"Bearer {key}"},
                     timeout=httpx.Timeout(timeout, connect=5))
    res.raise_for_status()
    return res.json()
