"""Ask a chat model for JSON, moving to the next provider when one fails."""

import base64
import json
import re

import httpx

from .client import LLMError, post
from .providers import providers
from ..config import env


def parse_json(text: str) -> dict:
    """Read the JSON object in a reply, even when it is wrapped in other text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    data = json.loads(match[0]) if match else None
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    return data


def ask_json(system: str, user: str, image: bytes | None = None) -> tuple[dict, str]:
    """Return (JSON reply, provider name) from the first provider that works."""
    errors = []
    for p in providers():
        model = p.vision_model if image else p.model
        if not image:
            from ..agent.prompts import PLAN, JUDGE

            task = (
                "REWRITE"
                if system == PLAN
                else "JUDGE"
                if system == JUDGE
                else "RERANK"
                if system.startswith("Rank passages")
                else "ANSWER"
            )
            model = env(task + "_MODEL", model)
        if not model:
            continue
        content = user
        if image:
            data = base64.b64encode(image).decode()
            content = [
                {"type": "text", "text": user},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{data}"},
                },
            ]
        body = {
            "model": model,
            "temperature": float(env("LLM_TEMPERATURE", "0")),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        try:
            timeout = int(env("LLM_TIMEOUT", "45"))
            if env("LLM_MAX_TOKENS"):
                body["max_tokens"] = int(env("LLM_MAX_TOKENS"))
            if p.name == "anthropic":
                if image:
                    content = [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": data,
                            },
                        },
                        {"type": "text", "text": user},
                    ]
                reply = post(
                    p.url + "/messages",
                    p.key,
                    dict(
                        model=model,
                        system=system,
                        max_tokens=1024,
                        temperature=body["temperature"],
                        messages=[dict(role="user", content=content)],
                    ),
                    timeout,
                )
                return parse_json(reply["content"][0]["text"]), p.name
            if env("LLM_JSON_MODE", "1") == "0":
                body.pop("response_format")
            reply = post(f"{p.url}/chat/completions", p.key, body, timeout)
            return parse_json(reply["choices"][0]["message"]["content"] or ""), p.name
        except (
            LLMError,
            httpx.HTTPError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            errors.append(f"{p.name}: {status or type(e).__name__}")
    raise LLMError(
        "No model could answer. " + ("; ".join(errors) or "No vision model is set up.")
    )
