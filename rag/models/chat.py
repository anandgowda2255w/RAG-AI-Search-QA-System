"""Ask a chat model for JSON, moving to the next provider when one fails."""
import base64
import json
import re

import httpx

from .client import LLMError, post
from .providers import providers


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
        if not model:
            continue
        content = user
        if image:
            data = base64.b64encode(image).decode()
            content = [{"type": "text", "text": user},
                       {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}]
        body = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        }
        try:
            reply = post(f"{p.url}/chat/completions", p.key, body, 300 if p.name == "Ollama" else 60)
            return parse_json(reply["choices"][0]["message"]["content"] or ""), p.name
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            errors.append(f"{p.name}: {status or type(e).__name__}")
    raise LLMError("No model could answer. " + ("; ".join(errors) or "No vision model is set up."))
