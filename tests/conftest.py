import os

import numpy as np
import pytest

from rag.config import DIMENSIONS
from rag.models import embeddings
from rag.retrieval.keyword import tokens


def fake_embed(texts, model, query=False):
    """Word-count vectors: good enough to test storage and search without a model."""
    vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
    for row, text in zip(vectors, texts):
        for token in tokens(text):
            row[sum(map(ord, token)) * 31 % DIMENSIONS] += 1
        row[0] += 0.01
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "embed", fake_embed)
    if request.param == "sqlite":
        from rag.storage.sqlite_store import SQLiteStore
        return SQLiteStore(str(tmp_path / "t.db"))
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    from rag.storage.postgres_store import PostgresStore
    store = PostgresStore(url)
    for name, _ in store.documents():
        store.delete(name)
    return store
