"""All model HTTP passes through a deny-by-default privacy boundary."""

import httpx, time
from contextvars import ContextVar
from urllib.parse import urlsplit
from ..config import env


class LLMError(Exception):
    pass


remote = ContextVar("public_sample", default=False)
usage = ContextVar("usage", default=None)
http = httpx.Client(trust_env=False, follow_redirects=False)


def local(url):
    return urlsplit(url).hostname in {
        "localhost",
        "127.0.0.1",
        "::1",
        "host.docker.internal",
        "ollama",
    }


def post(url, key, body, timeout=60):
    if not local(url) and (not remote.get() or not url.startswith("https://")):
        raise LLMError("Private request blocked")
    headers = {"Authorization": f"Bearer {key}"}
    if url.endswith("/messages"):
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    retries = max(0, min(2, int(env("LLM_MAX_RETRIES", "1"))))
    for attempt in range(retries + 1):
        response = http.post(
            url, json=body, headers=headers, timeout=httpx.Timeout(timeout, connect=3)
        )
        if response.status_code not in (429, 502, 503, 504) or attempt == retries:
            break
        time.sleep(0.3 * (attempt + 1))
    response.raise_for_status()
    obj = response.json()
    log = usage.get()
    if log is not None:
        u = obj.get("usage", {})
        log.append(
            dict(
                model=body.get("model"),
                remote=not local(url),
                input=u.get("prompt_tokens", u.get("input_tokens")),
                output=u.get("completion_tokens", u.get("output_tokens")),
            )
        )
    return obj
