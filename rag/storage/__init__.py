"""Where chunks live: SQLite by default, PostgreSQL when DATABASE_URL is set."""
from pathlib import Path

from ..config import env
from .sqlite_store import SQLiteStore


def open_store(workspace=None):
    url = env("DATABASE_URL")
    if url:
        from .postgres_store import PostgresStore
        return PostgresStore(url, workspace)
    path = Path(env("RAG_DB", "data/rag.db"))
    if workspace and workspace != "legacy":
        path = path.parent / (path.name + ".workspaces") / (workspace + ".db")
    return SQLiteStore(str(path))
