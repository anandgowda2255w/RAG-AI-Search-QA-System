"""REST API. Start it with: uvicorn api.main:app"""
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from rag import agent
from rag.ingestion.loader import add_file
from rag.models.client import LLMError
from rag.storage import open_store

app = FastAPI(title="Grounded RAG")
store = open_store()


class Question(BaseModel):
    question: str
    history: list[tuple[str, str]] = []


@app.get("/documents")
def list_documents() -> list[dict]:
    return [{"name": name, "passages": count} for name, count in store.documents()]


@app.post("/documents", status_code=201)
def add_document(file: UploadFile) -> dict:
    try:
        count, warnings = add_file(store, file.filename or "upload", file.file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"passages": count, "warnings": warnings}


@app.delete("/documents/{name}", status_code=204)
def delete_document(name: str) -> None:
    store.delete(name)


@app.post("/ask")
def ask(body: Question) -> dict:
    state = {}
    try:
        for _, state in agent.run(store, body.question, body.history):
            pass
    except LLMError as e:
        raise HTTPException(503, str(e))
    return {
        "answer": state["answer"],
        "claims": [{"text": c["text"], "quote": c["quote"], "document": c["source"].document,
                    "page": c["source"].page} for c in state.get("claims", [])],
    }
