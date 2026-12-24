"""Documents, passages and vectors in one SQLite file.

SQLite is the only thing saved to disk. Search indexes are rebuilt from it in memory,
so they can't drift out of step with it, and a crash can't leave half a save behind.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from rag_system.chunking import Span
from rag_system.errors import DocumentNotFound, EmbeddingMismatch
from rag_system.models import Document

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id);
"""

LIST_DOCUMENTS = """
SELECT d.id, d.name, d.title, length(d.text) AS characters, d.created_at,
       (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunks
FROM documents d
"""


@dataclass(frozen=True)
class StoredChunk:
    document_id: str
    document: str
    title: str
    text: str
    start: int
    end: int


class Store:
    def __init__(self, path: Path, embedder: str, dimensions: int) -> None:
        self.path = path
        self.dimensions = dimensions
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
        with self._connect() as db:
            wanted = f"{embedder}/{dimensions}"
            db.execute("INSERT OR IGNORE INTO meta VALUES ('embedder', ?)", (wanted,))
            db.execute("INSERT OR IGNORE INTO meta VALUES ('revision', '0')")
            found = db.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()[0]
        if found != wanted:
            raise EmbeddingMismatch(
                f"{path} was built with {found}, but the settings ask for {wanted}. "
                "Vectors from different models can't be compared. "
                "Use a new RAG_DATABASE and ingest the documents again."
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def revision(self) -> int:
        with self._connect() as db:
            return int(db.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()[0])

    def documents(self) -> list[Document]:
        with self._connect() as db:
            rows = db.execute(LIST_DOCUMENTS + "ORDER BY d.name").fetchall()
        return [Document.model_validate(dict(row)) for row in rows]

    def document(self, document_id: str) -> Document:
        with self._connect() as db:
            row = db.execute(LIST_DOCUMENTS + "WHERE d.id = ?", (document_id,)).fetchone()
        if row is None:
            raise DocumentNotFound(f"There is no document with id {document_id}.")
        return Document.model_validate(dict(row))

    def text(self, document_id: str) -> str:
        with self._connect() as db:
            row = db.execute("SELECT text FROM documents WHERE id = ?", (document_id,)).fetchone()
        if row is None:
            raise DocumentNotFound(f"There is no document with id {document_id}.")
        return str(row["text"])

    def has(self, document_id: str, name: str) -> bool:
        with self._connect() as db:
            query = "SELECT 1 FROM documents WHERE id = ? AND name = ?"
            return db.execute(query, (document_id, name)).fetchone() is not None

    def save(
        self,
        document_id: str,
        name: str,
        title: str,
        text: str,
        spans: list[Span],
        vectors: np.ndarray,
    ) -> None:
        """Add a document, replacing any earlier version with the same name."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE name = ? OR id = ?", (name, document_id))
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (document_id, name, title, text, now),
            )
            db.executemany(
                "INSERT INTO chunks (document_id, start, end, vector) VALUES (?, ?, ?, ?)",
                [
                    (document_id, span.start, span.end, vector.astype(np.float32).tobytes())
                    for span, vector in zip(spans, vectors, strict=True)
                ],
            )
            self._bump(db)

    def delete(self, document_id: str) -> None:
        with self._connect() as db:
            if db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount == 0:
                raise DocumentNotFound(f"There is no document with id {document_id}.")
            self._bump(db)

    def load(self) -> tuple[int, list[StoredChunk], np.ndarray]:
        """Read everything search needs, as of a single revision."""
        with self._connect() as db:
            db.execute("BEGIN")
            revision = int(
                db.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()[0]
            )
            documents = {row["id"]: row for row in db.execute("SELECT * FROM documents")}
            rows = db.execute("SELECT * FROM chunks ORDER BY id").fetchall()
        chunks = []
        for row in rows:
            document = documents[row["document_id"]]
            text = document["text"][row["start"] : row["end"]]
            chunks.append(
                StoredChunk(
                    document["id"],
                    document["name"],
                    document["title"],
                    text,
                    row["start"],
                    row["end"],
                )
            )
        joined = b"".join(row["vector"] for row in rows)
        vectors = np.frombuffer(joined, dtype=np.float32).reshape(-1, self.dimensions)
        return revision, chunks, vectors

    @staticmethod
    def _bump(db: sqlite3.Connection) -> None:
        db.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'revision'")
