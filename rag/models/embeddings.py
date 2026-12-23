"""Local embeddings only. Keep 1024-wide pgvector compatible with older libraries."""

import numpy as np
import httpx
from ..config import DIMENSIONS, env
from .providers import ollama_url
from .client import LLMError, post


def embed_model():
    """The configured model, else the bundled local one when it is downloaded, else Ollama's."""
    from . import local

    default = local.MODELS["embed"]["repo"] if local.installed("embed") else "bge-m3"
    return env("EMBEDDING_MODEL", env("EMBED_MODEL", default))


def embed(texts, model, query=False):
    try:
        if model == "gemini-embedding-2":
            raise LLMError("Reindex legacy hosted embeddings locally")
        if model == "intfloat/multilingual-e5-small":
            from .local import encode

            vectors = encode(texts, query)
        else:
            rows = []
            for i in range(0, len(texts), 16):
                reply = post(
                    ollama_url() + "/embeddings",
                    "ollama",
                    dict(model=model, input=texts[i : i + 16]),
                    timeout=15,
                )
                rows.extend(x["embedding"] for x in reply["data"])
            vectors = np.asarray(rows, dtype=np.float32)
        if (
            vectors.ndim != 2
            or len(vectors) != len(texts)
            or not 0 < vectors.shape[1] <= DIMENSIONS
        ):
            raise ValueError()
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or (norm == 0).any():
            raise ValueError()
        return np.pad(vectors / norm, ((0, 0), (0, DIMENSIONS - vectors.shape[1])))
    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
    ) as exc:
        raise LLMError("Local embeddings unavailable") from exc
