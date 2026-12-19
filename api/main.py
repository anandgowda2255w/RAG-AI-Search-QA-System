"""REST API. Start it with: uvicorn api.main:app"""

from functools import lru_cache

from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from rag import service as agent, demo
from rag.ingestion.loader import add_file
from rag.models.client import LLMError
from rag.storage import open_store

from rag.workspaces import workspace_for

public_store = demo.Demo()
app = FastAPI(title="Grounded RAG")
workspace_store = lru_cache(maxsize=128)(open_store)


def library(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        HTTPBearer(auto_error=False)
    ),
):
    if not credentials and demo.enabled():
        return public_store
    workspace = workspace_for(credentials.credentials if credentials else "")
    if not workspace:
        raise HTTPException(
            401, "Library access key required", headers={"WWW-Authenticate": "Bearer"}
        )
    return workspace_store(workspace)


@app.get("/health")
def health():
    return {"status": "ok", "demo": demo.enabled()}


class Question(BaseModel):
    question: str
    history: list[tuple[str, str]] = []


@app.get("/documents")
def list_documents(store=Depends(library)) -> list[dict]:
    return [{"name": name, "passages": count} for name, count in store.documents()]


@app.post("/documents", status_code=201)
def add_document(file: UploadFile, store=Depends(library)) -> dict:
    if isinstance(store, demo.Demo):
        raise HTTPException(403, "Read-only demo")
    try:
        count, warnings = add_file(store, file.filename or "upload", file.file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"passages": count, "warnings": warnings}


@app.delete("/documents/{name}", status_code=204)
def delete_document(name: str, store=Depends(library)) -> None:
    if isinstance(store, demo.Demo):
        raise HTTPException(403, "Read-only demo")
    store.delete(name)


@app.post("/ask")
def ask(body: Question, store=Depends(library)) -> dict:
    state = {}
    try:
        for _, state in agent.run(store, body.question, body.history):
            pass
    except LLMError as e:
        raise HTTPException(503, str(e))
    return {
        "trace": state.get("trace"),
        "answer": state["answer"],
        "claims": [
            {
                "text": c["text"],
                "quote": c["quote"],
                "document": c["source"].document,
                "page": c["source"].page,
            }
            for c in state.get("claims", [])
        ],
    }
