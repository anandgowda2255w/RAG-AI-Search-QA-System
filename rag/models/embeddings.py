"""Text embeddings for search by meaning."""
import httpx
import numpy as np

from ..config import DIMENSIONS, env
from .client import LLMError, post
from .providers import cloudflare, ollama_url

BGE, GEMINI_EMBED = "bge-m3", "gemini-embedding-2"


def embed_model() -> str:
    """The model for new documents. Each chunk remembers which one was used."""
    if choice := env("EMBED_MODEL"):
        return choice
    return GEMINI_EMBED if env("GEMINI_API_KEY") and not cloudflare() else BGE


def embed(texts: list[str], model: str, query: bool = False) -> np.ndarray:
    """Unit-length vectors, one row per text."""
    if model == GEMINI_EMBED:
        texts = [f"task: question answering | query: {t}" if query else f"title: none | text: {t}" for t in texts]
        backends = [("https://generativelanguage.googleapis.com/v1beta/openai", env("GEMINI_API_KEY"),
                     GEMINI_EMBED, {"dimensions": DIMENSIONS})]
    else:
        # The same BGE-M3 model runs in both places, so its vectors are interchangeable
        backends = [(ollama_url(), "ollama", BGE, {})]
        if cf := cloudflare():
            backends.insert(0, (f"{cf[0]}/v1", cf[1], "@cf/baai/bge-m3", {}))

    for url, key, name, extra in backends:
        try:
            rows = []
            for i in range(0, len(texts), 16):
                rows += _embed_batch(url, key, name, texts[i:i + 16], extra)
            vectors = np.array(rows, dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        except (httpx.HTTPError, ValueError, KeyError):
            continue
    raise LLMError(f"No provider could run the {model} embedding model")


def _embed_batch(url: str, key: str, model: str, texts: list[str], extra: dict) -> list:
    data = post(f"{url}/embeddings", key, {"model": model, "input": texts, **extra})["data"]
    if len(data) == len(texts):
        return [d["embedding"] for d in data]
    if len(texts) == 1:
        raise ValueError("no embedding returned")
    # Some multimodal models merge a batch into one vector, so send texts one at a time
    return [row for t in texts for row in _embed_batch(url, key, model, [t], extra)]
