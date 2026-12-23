"""Chunks in PostgreSQL, with vector search by pgvector."""
import numpy as np
import psycopg
from psycopg import sql
from pgvector.psycopg import register_vector

from ..config import DIMENSIONS
from ..ingestion.chunk import Chunk
from .exists import DocumentExists


class PostgresStore:
    def __init__(self, url: str, workspace=None):
        schema = "public" if workspace in (None, "legacy") else "rag_" + workspace
        select_schema = sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema))
        def connect():
            db = psycopg.connect(url)
            db.execute(select_schema)
            register_vector(db)
            return db

        with psycopg.connect(url) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
            db.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
            db.execute(select_schema)
            db.execute(f"""CREATE TABLE IF NOT EXISTS chunks (
                id BIGSERIAL PRIMARY KEY, document TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL,
                image BYTEA, model TEXT, embedding vector({DIMENSIONS}))""")
            db.execute("CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks "
                       "USING hnsw (embedding vector_cosine_ops)")
        self._connect = connect

    def _run(self, sql: str, args=()) -> list:
        with self._connect() as db:
            cursor = db.execute(sql, args)
            return cursor.fetchall() if cursor.description else []

    def add(self, document: str, chunks: list[Chunk], vectors: np.ndarray | None, model: str,
            replace: bool = True) -> None:
        rows = [(document, c.page, c.text, c.image, None if vectors is None else model,
                 None if vectors is None else vectors[i]) for i, c in enumerate(chunks)]
        with self._connect() as db, db.cursor() as cursor:
            # Until the commit, nobody else can add the same name to this library
            cursor.execute("SELECT pg_advisory_xact_lock(hashtextextended(current_schema() || ':' || %s, 0))",
                           (document,))
            if not replace and cursor.execute("SELECT 1 FROM chunks WHERE document = %s LIMIT 1",
                                              (document,)).fetchone():
                raise DocumentExists(document)
            cursor.execute("DELETE FROM chunks WHERE document = %s", (document,))
            cursor.executemany("INSERT INTO chunks (document, page, text, image, model, embedding) "
                               "VALUES (%s, %s, %s, %s, %s, %s)", rows)

    def delete(self, document: str) -> None:
        self._run("DELETE FROM chunks WHERE document = %s", (document,))

    def documents(self) -> list[tuple[str, int]]:
        return self._run("SELECT document, COUNT(*) FROM chunks GROUP BY document ORDER BY document")

    def chunks(self) -> list[Chunk]:
        rows = self._run("SELECT id, document, page, text FROM chunks ORDER BY id")
        return [Chunk(text, page, None, id, document) for id, document, page, text in rows]

    def image(self, id: int) -> bytes | None:
        rows = self._run("SELECT image FROM chunks WHERE id = %s", (id,))
        return rows[0][0] if rows else None

    def models(self) -> list[str]:
        return [m for m, in self._run("SELECT DISTINCT model FROM chunks WHERE model IS NOT NULL")]

    def nearest(self, vector: np.ndarray, model: str, k: int) -> list[int]:
        return [id for id, in self._run(
            "SELECT id FROM chunks WHERE model = %s ORDER BY embedding <=> %s LIMIT %s", (model, vector, k))]
