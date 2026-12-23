"""Chunks in one local SQLite file. Needs no setup."""
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from ..ingestion.chunk import Chunk
from .exists import DocumentExists


class SQLiteStore:
    def __init__(self, path: str = "data/rag.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._run("""CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY, document TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL,
            image BLOB, model TEXT, embedding BLOB)""")

    def _run(self, sql: str, args=()) -> list:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def add(self, document: str, chunks: list[Chunk], vectors: np.ndarray | None, model: str,
            replace: bool = True) -> None:
        """Save a document, replacing an earlier version with the same name unless told not to."""
        rows = [(document, c.page, c.text, c.image, None if vectors is None else model,
                 None if vectors is None else vectors[i].tobytes()) for i, c in enumerate(chunks)]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")  # nobody adds the same name between the check and the save
            if not replace and db.execute("SELECT 1 FROM chunks WHERE document = ?", (document,)).fetchone():
                raise DocumentExists(document)
            db.execute("DELETE FROM chunks WHERE document = ?", (document,))
            db.executemany("INSERT INTO chunks (document, page, text, image, model, embedding) "
                           "VALUES (?, ?, ?, ?, ?, ?)", rows)

    def delete(self, document: str) -> None:
        self._run("DELETE FROM chunks WHERE document = ?", (document,))

    def documents(self) -> list[tuple[str, int]]:
        return self._run("SELECT document, COUNT(*) FROM chunks GROUP BY document ORDER BY document")

    def chunks(self) -> list[Chunk]:
        rows = self._run("SELECT id, document, page, text FROM chunks ORDER BY id")
        return [Chunk(text, page, None, id, document) for id, document, page, text in rows]

    def image(self, id: int) -> bytes | None:
        rows = self._run("SELECT image FROM chunks WHERE id = ?", (id,))
        return rows[0][0] if rows else None

    def models(self) -> list[str]:
        return [m for m, in self._run("SELECT DISTINCT model FROM chunks WHERE model IS NOT NULL")]

    def nearest(self, vector: np.ndarray, model: str, k: int) -> list[int]:
        rows = self._run("SELECT id, embedding FROM chunks WHERE model = ?", (model,))
        if not rows:
            return []
        scores = np.stack([np.frombuffer(e, np.float32) for _, e in rows]) @ vector
        return [rows[i][0] for i in np.argsort(-scores)[:k]]
