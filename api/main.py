"""REST API. Start it with: uvicorn api.main:app"""

import logging
from functools import lru_cache
from pathlib import PurePath
from typing import Annotated

from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from rag import service as agent, demo
from rag.ingestion.loader import add_file
from rag.models.client import LLMError
from rag.storage import open_store
from rag.storage.exists import DocumentExists

from rag.config import env
from rag.workspaces import configured, workspace_for

from .limits import BodyLimit, Rate, max_upload

log = logging.getLogger("rag.api")
configured()  # stop at start-up, not at the first request, when a key is weak
public_store = demo.Demo()
app = FastAPI(title="Grounded RAG")
app.add_middleware(BodyLimit)
rate = Rate()
workspace_store = lru_cache(maxsize=128)(open_store)


def library(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(
        HTTPBearer(auto_error=False)
    ),
):
    if not credentials and demo.enabled():
        limit("demo:" + (request.client.host if request.client else ""))
        return public_store
    workspace = workspace_for(credentials.credentials if credentials else "")
    if not workspace:
        raise HTTPException(
            401, "Library access key required", headers={"WWW-Authenticate": "Bearer"}
        )
    limit("library:" + workspace)
    return workspace_store(workspace)


def limit(caller: str):
    if not rate.allow(caller, int(env("RATE_PER_MINUTE", "60"))):
        raise HTTPException(429, "Too many requests. Try again in a minute.", headers={"Retry-After": "60"})


@app.get("/health")
def health():
    return {"status": "ok", "demo": demo.enabled()}


Text = Annotated[str, Field(max_length=20_000)]


class Question(BaseModel):
    question: Text
    history: list[tuple[Text, Text]] = Field(default=[], max_length=50)


@app.get("/documents")
def list_documents(store=Depends(library)) -> list[dict]:
    return [{"name": name, "passages": count} for name, count in store.documents()]


@app.post("/documents", status_code=201)
def add_document(file: UploadFile, replace: bool = False, store=Depends(library)) -> dict:
    """409 when the name is taken. Send ?replace=true to put a new version in its place."""
    if isinstance(store, demo.Demo):
        raise HTTPException(403, "Read-only demo")
    try:
        # the last part only: a name with a slash could never be deleted through its URL
        name = PurePath((file.filename or "").replace("\\", "/")).name or "upload"
        data = file.file.read(max_upload() + 1)
        if len(data) > max_upload():
            raise HTTPException(413, f"Files can be up to {env('MAX_UPLOAD_MB', '25')} MB")
        count, warnings = add_file(store, name, data, replace)
    except DocumentExists as e:
        raise HTTPException(409, str(e))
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
                "section": c.get("section"),
                "effective": c.get("effective"),
                "relevance": c.get("relevance"),
            }
            for c in state.get("claims", [])
        ],
        # Parts of the question the documents don't answer, and older versions that were left out
        "unsupported": state.get("unsupported", []),
        "superseded": state.get("superseded", []),
    }
