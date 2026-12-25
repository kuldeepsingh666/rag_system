"""Documents, passages and vectors in one SQLite file.

SQLite is the only thing saved to disk. Search indexes are rebuilt from it in memory,
so they can't drift out of step with it, and a crash can't leave half a save behind.
"""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rag_system.chunking import Span
from rag_system.errors import DocumentNotFound
from rag_system.loading import Contents
from rag_system.models import Document

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    scanned_pages TEXT NOT NULL DEFAULT '[]',
    unread_pages TEXT NOT NULL DEFAULT '[]'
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
       d.scanned_pages, d.unread_pages,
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
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            columns = [row["name"] for row in db.execute("PRAGMA table_info(documents)")]
            for column in ("scanned_pages", "unread_pages"):
                if column not in columns:  # The file is from before version 1.3.
                    db.execute(f"ALTER TABLE documents ADD {column} TEXT NOT NULL DEFAULT '[]'")
            db.execute("INSERT OR IGNORE INTO meta VALUES ('embedder', '')")
            db.execute("INSERT OR IGNORE INTO meta VALUES ('revision', '0')")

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
        """Goes up with every change, so other processes know when to reload."""
        with self._connect() as db:
            return int(_meta(db, "revision"))

    def embedder(self) -> str:
        """The embedding model that made the stored vectors. Empty if there are none."""
        with self._connect() as db:
            return _meta(db, "embedder")

    def documents(self) -> list[Document]:
        with self._connect() as db:
            rows = db.execute(LIST_DOCUMENTS + "ORDER BY d.name").fetchall()
        return [_document(row) for row in rows]

    def document(self, document_id: str) -> Document:
        with self._connect() as db:
            row = db.execute(LIST_DOCUMENTS + "WHERE d.id = ?", (document_id,)).fetchone()
        if row is None:
            raise DocumentNotFound(f"There is no document with id {document_id}.")
        return _document(row)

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
        contents: Contents,
        spans: list[Span],
        vectors: Sequence[bytes],
    ) -> None:
        """Add a document, replacing any earlier version with the same name."""
        now = datetime.now(UTC).isoformat()
        text, *pages = contents
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE name = ? OR id = ?", (name, document_id))
            db.execute(
                """INSERT INTO documents
                (id, name, title, text, created_at, scanned_pages, unread_pages)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (document_id, name, title, text, now, *map(json.dumps, pages)),
            )
            db.executemany(
                "INSERT INTO chunks (document_id, start, end, vector) VALUES (?, ?, ?, ?)",
                [
                    (document_id, span.start, span.end, vector)
                    for span, vector in zip(spans, vectors, strict=True)
                ],
            )
            self._bump(db)

    def delete(self, document_id: str) -> None:
        with self._connect() as db:
            if db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount == 0:
                raise DocumentNotFound(f"There is no document with id {document_id}.")
            self._bump(db)

    def replace_vectors(self, embedder: str, vectors: Sequence[bytes]) -> None:
        """Swap every vector at once. `vectors` is in the order that `load` returns chunks."""
        with self._connect() as db:
            ids = [row["id"] for row in db.execute("SELECT id FROM chunks ORDER BY id")]
            pairs = list(zip(vectors, ids, strict=True))
            db.executemany("UPDATE chunks SET vector = ? WHERE id = ?", pairs)
            db.execute("UPDATE meta SET value = ? WHERE key = 'embedder'", (embedder,))
            self._bump(db)

    def load(self) -> tuple[int, list[StoredChunk], list[bytes]]:
        """Read everything search needs, as of a single revision."""
        with self._connect() as db:
            db.execute("BEGIN")
            revision = int(_meta(db, "revision"))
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
        return revision, chunks, [row["vector"] for row in rows]

    @staticmethod
    def _bump(db: sqlite3.Connection) -> None:
        db.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'revision'")


def _document(row: sqlite3.Row) -> Document:
    pages = {name: json.loads(row[name]) for name in ("scanned_pages", "unread_pages")}
    return Document.model_validate({**row, **pages})


def _meta(db: sqlite3.Connection, key: str) -> str:
    return str(db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()[0])
