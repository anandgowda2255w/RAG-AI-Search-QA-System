"""Where chunks live: SQLite by default, PostgreSQL when DATABASE_URL is set."""
from ..config import env
from .sqlite_store import SQLiteStore


def open_store():
    url = env("DATABASE_URL")
    if url:
        from .postgres_store import PostgresStore
        return PostgresStore(url)
    return SQLiteStore(env("RAG_DB", "data/rag.db"))
