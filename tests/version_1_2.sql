-- What version 1.2 saved after adding one document.
BEGIN TRANSACTION;
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    vector BLOB NOT NULL
);
INSERT INTO "chunks" VALUES(1,'444bc64ef882e823',0,40,X'');
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
INSERT INTO "documents" VALUES('444bc64ef882e823','report.txt','Annual report','Annual report

Revenue was $45M in 2022.','2026-12-25T04:04:56.714921+00:00');
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO "meta" VALUES('embedder','');
INSERT INTO "meta" VALUES('revision','1');
CREATE INDEX chunks_by_document ON chunks(document_id);
COMMIT;
