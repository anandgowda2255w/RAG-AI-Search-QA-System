"""Which model providers are set up, in the order they are tried.

Every chat provider speaks the OpenAI chat format, so one small client covers them all.
"""

from dataclasses import dataclass

from ..config import env


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    key: str
    model: str
    vision_model: str = ""


def legacy() -> list[Provider]:
    """Chat providers in the order they are tried."""
    found = []
    if key := env("GEMINI_API_KEY"):
        model = env("GEMINI_MODEL", "gemini-3.8-flash")
        found.append(
            Provider(
                "Gemini",
                "https://generativelanguage.googleapis.com/v1beta/openai",
                key,
                model,
                model,
            )
        )
    if key := env("GROQ_API_KEY"):
        found.append(
            Provider(
                "Groq",
                "https://api.groq.com/openai/v1",
                key,
                env("GROQ_MODEL", "openai/gpt-oss-120b"),
                env("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
            )
        )
    if (key := env("OPENAI_API_KEY")) and (model := env("OPENAI_MODEL")):
        found.append(Provider("OpenAI", "https://api.openai.com/v1", key, model, model))
    found.append(
        Provider(
            "Ollama",
            ollama_url(),
            "ollama",
            env("OLLAMA_MODEL", "qwen2.5:3b"),
            env("OLLAMA_VISION_MODEL"),
        )
    )
    return found


def ollama_url() -> str:
    return env("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/v1"


def cloudflare() -> tuple[str, str] | None:
    account, token = env("CLOUDFLARE_ACCOUNT_ID"), env("CLOUDFLARE_API_TOKEN")
    return (
        (f"https://api.cloudflare.com/client/v4/accounts/{account}/ai", token)
        if account and token
        else None
    )


ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "mistral": "https://api.mistral.ai/v1",
}


def providers():
    key = env("LLM_API_KEY")
    model = env("LLM_MODEL")
    url = env("LLM_BASE_URL").rstrip("/")
    if not (key or model or url):
        return legacy()
    name = env("LLM_PROVIDER").lower() or next(
        (
            n
            for prefix, n in (
                ("sk-ant-", "anthropic"),
                ("sk-or-", "openrouter"),
                ("gsk_", "groq"),
                ("AIza", "gemini"),
                ("sk-", "openai"),
            )
            if key.startswith(prefix)
        ),
        "custom" if url else "ollama" if not key else "",
    )
    if not url:
        url = ollama_url() if name == "ollama" else ENDPOINTS.get(name, "")
    if not url or not model or (key and name == "ollama"):
        return []
    return [Provider(name, url, key or "ollama", model, env("VISION_MODEL", model))]
