import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api import main
from rag.ingestion.chunk import Chunk
from rag.workspaces import digest

KEY_A, KEY_B = "a" * 32, "b" * 32


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_api_isolates_libraries(monkeypatch, tmp_path, backend):
    url = os.getenv("TEST_DATABASE_URL") if backend == "postgres" else ""
    if url is None:
        pytest.skip("TEST_DATABASE_URL is not set")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("RAG_DB", str(tmp_path / "original.db"))
    import json
    suffix = uuid4().hex
    monkeypatch.setenv("RAG_WORKSPACES", json.dumps({"a" + suffix: KEY_A, "b" + suffix: digest(KEY_B)}))
    main.workspace_store.cache_clear()
    if backend == "sqlite":
        main.open_store().add("old.txt", [Chunk("old")], None, "")
    client = TestClient(main.app)
    a = {"Authorization": "Bearer " + KEY_A}
    b = {"Authorization": "Bearer " + KEY_B}

    def ingest(store, name, data, replace):
        store.add(name, [Chunk(data.decode())], None, "")
        return 1, []

    def answer(store, question, history):
        yield "answer", {"answer": store.chunks()[0].text}

    monkeypatch.setattr(main, "add_file", ingest)
    monkeypatch.setattr(main.agent, "run", answer)
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"Authorization": "Bearer wrong"}).status_code == 401
    for headers, content in [(a, "alpha"), (b, "beta")]:
        assert client.get("/documents", headers=headers).json() == []
        assert client.post("/documents", headers=headers, files={"file": ("same.txt", content)}).status_code == 201
    for headers, content in [(a, "alpha"), (b, "beta")]:
        assert client.post("/ask", headers=headers, json={"question": "what?"}).json()["answer"] == content
    assert client.delete("/documents/same.txt", headers=a).status_code == 204
    assert client.get("/documents", headers=b).json() == [{"name": "same.txt", "passages": 1}]
    main.workspace_store.cache_clear()
