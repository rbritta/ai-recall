"""The index: one SQLite file with the documents, their chunks, a full-text index and the vectors.

Words are searched with SQLite's FTS5 (BM25 ranking, accents folded). Vectors are float16 blobs keyed by
the hash of the text that was embedded, so a chunk whose text did not change is never embedded twice,
even when its document is re-indexed. There is no vector database: a brute-force dot product in numpy
over a few hundred thousand chunks takes milliseconds, and there is one less moving part to corrupt.

One writer (sync) and any number of readers (search, the MCP server) can use the file at once (WAL).
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

if os.name == "nt":
    import msvcrt

    def _try_lock(fh) -> bool:
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fh) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fh) -> bool:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fh) -> None:
        fcntl.flock(fh, fcntl.LOCK_UN)


class Busy(Exception):
    """Another sync holds the index."""


SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY,
  source TEXT NOT NULL,
  key TEXT NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  time REAL,
  uri TEXT NOT NULL DEFAULT '',
  kind TEXT NOT NULL DEFAULT 'text',
  fingerprint TEXT NOT NULL,
  meta TEXT,
  indexed_at REAL NOT NULL,
  UNIQUE(source, key)
);
CREATE INDEX IF NOT EXISTS docs_time ON docs(time);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY,
  doc_id INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL,
  text TEXT NOT NULL,
  heading TEXT NOT NULL DEFAULT '',
  start_line INTEGER,
  end_line INTEGER,
  hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id, ord);
CREATE INDEX IF NOT EXISTS chunks_hash ON chunks(hash);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, heading, text, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS vectors(hash TEXT PRIMARY KEY, v BLOB NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vocab USING fts5vocab('chunks_fts', 'row');
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        if self.get_meta("schema") is None:
            self.set_meta("schema", SCHEMA_VERSION)
            self.db.commit()

    def close(self):
        self.db.close()

    @contextmanager
    def writer(self, wait: float = 60.0):
        """One sync at a time per index, across processes: a second one waits up to `wait` seconds, then
        raises Busy. (SQLite serializes single writes, not a sync's read-then-write of a document.)"""
        fh = open(self.path.with_name(self.path.name + ".lock"), "a+b")
        try:
            deadline = time.monotonic() + wait
            while not _try_lock(fh):
                if time.monotonic() >= deadline:
                    raise Busy(f"another sync is running on this index ({self.path.name}); try again when it ends")
                time.sleep(0.2)
            try:
                yield
            finally:
                _unlock(fh)
        finally:
            fh.close()

    # meta -----------------------------------------------------------------------------------------

    def get_meta(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, json.dumps(value)))

    def generation(self) -> int:
        """Grows on every change, so a reader knows when its cached vectors are stale."""
        return int(self.get_meta("generation", 0))

    def bump(self) -> None:
        self.set_meta("generation", self.generation() + 1)

    # documents ------------------------------------------------------------------------------------

    def fingerprints(self, source: str) -> dict[str, str]:
        return dict(self.db.execute("SELECT key, fingerprint FROM docs WHERE source=?", (source,)))

    def _drop_chunks(self, doc_ids: list[int]) -> None:
        for at in range(0, len(doc_ids), 500):
            part = doc_ids[at : at + 500]
            marks = ",".join("?" * len(part))
            self.db.execute(f"DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id IN ({marks}))", part)
            self.db.execute(f"DELETE FROM chunks WHERE doc_id IN ({marks})", part)

    def delete_docs(self, source: str, keys: list[str]) -> None:
        ids = []
        for key in keys:
            row = self.db.execute("SELECT id FROM docs WHERE source=? AND key=?", (source, key)).fetchone()
            if row:
                ids.append(row[0])
        self._drop_chunks(ids)
        for at in range(0, len(ids), 500):
            part = ids[at : at + 500]
            self.db.execute(f"DELETE FROM docs WHERE id IN ({','.join('?' * len(part))})", part)

    def delete_source(self, source: str) -> int:
        ids = [r[0] for r in self.db.execute("SELECT id FROM docs WHERE source=?", (source,))]
        self._drop_chunks(ids)
        self.db.execute("DELETE FROM docs WHERE source=?", (source,))
        return len(ids)

    def put_doc(self, source: str, doc, chunks: list, hashes: list[str]) -> None:
        """Insert or replace one document and all its chunks."""
        row = self.db.execute("SELECT id FROM docs WHERE source=? AND key=?", (source, doc.key)).fetchone()
        meta = json.dumps(doc.meta, ensure_ascii=False) if doc.meta else None
        if row:
            doc_id = row[0]
            self._drop_chunks([doc_id])
            self.db.execute(
                "UPDATE docs SET title=?, time=?, uri=?, kind=?, fingerprint=?, meta=?, indexed_at=? WHERE id=?",
                (doc.title, doc.time, doc.uri, doc.kind, doc.fingerprint, meta, time.time(), doc_id),
            )
        else:
            doc_id = self.db.execute(
                "INSERT INTO docs(source, key, title, time, uri, kind, fingerprint, meta, indexed_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (source, doc.key, doc.title, doc.time, doc.uri, doc.kind, doc.fingerprint, meta, time.time()),
            ).lastrowid
        for ord_, (c, h) in enumerate(zip(chunks, hashes), 1):
            cid = self.db.execute(
                "INSERT INTO chunks(doc_id, ord, text, heading, start_line, end_line, hash) VALUES(?,?,?,?,?,?,?)",
                (doc_id, ord_, c.text, c.heading, c.start_line, c.end_line, h),
            ).lastrowid
            self.db.execute("INSERT INTO chunks_fts(rowid, title, heading, text) VALUES(?,?,?,?)", (cid, doc.title, c.heading, c.text))

    def commit(self) -> None:
        self.db.commit()

    # vectors --------------------------------------------------------------------------------------

    def missing_vectors(self, limit: int = 256, skip=()) -> list[sqlite3.Row]:
        """Chunks whose text has no vector yet: hash, and what to embed. `skip`: sources searched by words only."""
        skip = list(skip)
        return self.db.execute(
            f"""SELECT c.hash, d.title, c.heading, c.text FROM chunks c JOIN docs d ON d.id = c.doc_id
               WHERE NOT EXISTS (SELECT 1 FROM vectors v WHERE v.hash = c.hash)
                 AND d.source NOT IN ({",".join("?" * len(skip))})
               GROUP BY c.hash LIMIT ?""",
            (*skip, limit),
        ).fetchall()

    def count_missing_vectors(self, skip=()) -> int:
        skip = list(skip)
        return self.db.execute(
            f"""SELECT COUNT(DISTINCT c.hash) FROM chunks c JOIN docs d ON d.id = c.doc_id
               WHERE NOT EXISTS (SELECT 1 FROM vectors v WHERE v.hash = c.hash) AND d.source NOT IN ({",".join("?" * len(skip))})""",
            skip,
        ).fetchone()[0]

    def put_vectors(self, items: list[tuple[str, bytes]]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO vectors(hash, v) VALUES(?, ?)", items)

    def clear_vectors(self) -> None:
        self.db.execute("DELETE FROM vectors")

    def drop_orphan_vectors(self) -> int:
        return self.db.execute("DELETE FROM vectors WHERE hash NOT IN (SELECT hash FROM chunks)").rowcount

    def vector_rows(self):
        """chunk id, source, time and vector of every chunk that has one."""
        return self.db.execute(
            """SELECT c.id, d.source, d.time, v.v FROM chunks c JOIN docs d ON d.id = c.doc_id
               JOIN vectors v ON v.hash = c.hash"""
        )

    # reading --------------------------------------------------------------------------------------

    def keyword(self, match: str, limit: int, sources=None, since=None, until=None) -> list[tuple[int, float]]:
        where, args = ["chunks_fts MATCH ?"], [match]
        if sources:
            where.append(f"d.source IN ({','.join('?' * len(sources))})")
            args += list(sources)
        if since is not None:
            where.append("d.time >= ?")
            args.append(since)
        if until is not None:
            where.append("d.time < ?")
            args.append(until)
        sql = f"""SELECT c.id, bm25(chunks_fts, 2.0, 1.5, 1.0) AS rank FROM chunks_fts
                  JOIN chunks c ON c.id = chunks_fts.rowid JOIN docs d ON d.id = c.doc_id
                  WHERE {" AND ".join(where)} ORDER BY rank LIMIT ?"""
        try:
            return [(r[0], r[1]) for r in self.db.execute(sql, (*args, limit))]
        except sqlite3.OperationalError:
            return []

    def term_counts(self, terms: list[str]) -> tuple[dict[str, int], int]:
        """How many chunks hold each (folded) term, and how many chunks there are."""
        if not terms:
            return {}, 0
        total = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        marks = ",".join("?" * len(terms))
        counts = dict(self.db.execute(f"SELECT term, doc FROM chunks_vocab WHERE term IN ({marks})", terms))
        return counts, total

    def chunk(self, chunk_id: int) -> sqlite3.Row | None:
        return self.db.execute(
            """SELECT c.*, d.source, d.key, d.title, d.time, d.uri, d.kind, d.meta AS doc_meta
               FROM chunks c JOIN docs d ON d.id = c.doc_id WHERE c.id = ?""",
            (chunk_id,),
        ).fetchone()

    def lines_shared(self, doc_id: int, start: int, end: int) -> bool:
        """Whether more than one passage of a document has these lines (the parts of one long line)."""
        q = "SELECT COUNT(*) FROM chunks WHERE doc_id=? AND start_line=? AND end_line=?"
        return self.db.execute(q, (doc_id, start, end)).fetchone()[0] > 1

    def doc(self, source: str, key: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM docs WHERE source=? AND key=?", (source, key)).fetchone()

    def doc_chunks(self, doc_id: int) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM chunks WHERE doc_id=? ORDER BY ord", (doc_id,)).fetchall()

    def stats(self) -> dict[str, dict]:
        out = {}
        for r in self.db.execute(
            """SELECT d.source, COUNT(DISTINCT d.id) AS docs, COUNT(c.id) AS chunks, MAX(d.indexed_at) AS last
               FROM docs d LEFT JOIN chunks c ON c.doc_id = d.id GROUP BY d.source"""
        ):
            out[r["source"]] = {"docs": r["docs"], "chunks": r["chunks"], "last_indexed": r["last"]}
        return out
