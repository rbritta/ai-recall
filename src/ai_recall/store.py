"""The index: one SQLite file with the documents, their chunks, a full-text index and the vectors.

Words are searched with SQLite's FTS5 (BM25 ranking, accents folded). Vectors are float16 blobs keyed by
the embedder that made them and the hash of the text it embedded, so a chunk whose text did not change is
never embedded twice, even when its document is re-indexed, and a change of model keeps the old vectors
until the new set is complete. There is no vector database: a dot product in numpy over every vector
(scripts/bench.py measures it) and one less moving part to corrupt.

One writer (sync, one at a time: `writer`) and any number of readers (search, the MCP server) can use
the file at once (WAL).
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
            fh.seek(0)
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


@contextmanager
def file_lock(path: Path, wait: float, busy: str):
    """Hold an exclusive lock on `path` (made if missing) across processes; wait up to `wait` seconds for
    it, then raise Busy(`busy`)."""
    fh = open(path, "a+b")
    try:
        deadline = time.monotonic() + wait
        while not _try_lock(fh):
            if time.monotonic() >= deadline:
                raise Busy(busy)
            time.sleep(0.2)
        try:
            yield
        finally:
            _unlock(fh)
    finally:
        fh.close()


class Busy(Exception):
    """Another sync holds the index."""


class IndexTooNew(Exception):
    """The index file was made by a newer version of ai-recall."""


SCHEMA_VERSION = 2

VECTORS = "CREATE TABLE IF NOT EXISTS vectors(embedder TEXT NOT NULL, hash TEXT NOT NULL, v BLOB NOT NULL, PRIMARY KEY(embedder, hash))"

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
{vectors};
CREATE TABLE IF NOT EXISTS refused(embedder TEXT NOT NULL, hash TEXT NOT NULL, error TEXT, at REAL, PRIMARY KEY(embedder, hash));
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vocab USING fts5vocab('chunks_fts', 'row');
CREATE TABLE IF NOT EXISTS names(doc_id INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE, name TEXT NOT NULL, alias INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS names_name ON names(name);
CREATE INDEX IF NOT EXISTS names_doc ON names(doc_id);
""".format(vectors=VECTORS)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.parent.exists():
            self.path.parent.mkdir(parents=True)
            # the index holds a copy of every document: a folder made for it stays out of git
            (self.path.parent / ".gitignore").write_text("*\n", encoding="utf-8")
        self.db = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        schema = self.get_meta("schema")
        if schema is None:
            self.set_meta("schema", SCHEMA_VERSION)
            self.db.commit()
        elif schema > SCHEMA_VERSION:
            self.db.close()
            raise IndexTooNew(f"{self.path} was made by a newer ai-recall (index schema {schema}); upgrade ai-recall")
        elif schema < SCHEMA_VERSION:
            self._migrate(schema)

    def _migrate(self, schema: int) -> None:
        """Bring an index made by an earlier version up to date, keeping its vectors: in one transaction, so
        a crash leaves the old index, and taken by one process while another one waits."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            schema = self.get_meta("schema")  # another process may have done it while this one waited
            if schema < 2:
                # 1: vectors keyed by hash alone, for the one embedder named in meta
                self.db.execute("ALTER TABLE vectors RENAME TO vectors_v1")
                self.db.execute(VECTORS)
                self.db.execute(
                    "INSERT INTO vectors(embedder, hash, v) SELECT ?, hash, v FROM vectors_v1", (self.get_meta("embedder") or "",)
                )
                self.db.execute("DROP TABLE vectors_v1")
            self.set_meta("schema", SCHEMA_VERSION)
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def close(self):
        self.db.close()

    @contextmanager
    def writer(self, wait: float = 60.0):
        """One sync at a time per index, across processes: a second one waits up to `wait` seconds, then
        raises Busy. (SQLite serializes single writes, not a sync's read-then-write of a document.)"""
        busy = f"another sync is running on this index ({self.path.name}); try again when it ends"
        with file_lock(self.path.with_name(self.path.name + ".lock"), wait, busy):
            yield

    # meta -----------------------------------------------------------------------------------------

    def get_meta(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, json.dumps(value)))

    def generation(self) -> int:
        """Grows on every change."""
        return int(self.get_meta("generation", 0))

    def vector_generation(self) -> int:
        """Grows on every change to what search by meaning reads, so a reader knows its vectors are stale
        (and does not reload them for a change to a source searched by words only)."""
        return int(self.get_meta("vector_generation", 0))

    def bump(self, vectors: bool = True) -> None:
        self.set_meta("generation", self.generation() + 1)
        if vectors:
            self.set_meta("vector_generation", self.vector_generation() + 1)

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

    def put_doc(self, source: str, doc, chunks: list, hashes: list[str], names=()) -> None:
        """Insert or replace one document, all its chunks, and the names an exact query finds it by:
        (name as `name_key` makes it, whether it is an alias)."""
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
        self.db.execute("DELETE FROM names WHERE doc_id=?", (doc_id,))
        self.db.executemany("INSERT INTO names(doc_id, name, alias) VALUES(?,?,?)", [(doc_id, n, int(a)) for n, a in names])

    def commit(self) -> None:
        self.db.commit()

    # vectors --------------------------------------------------------------------------------------

    _MISSING = """FROM chunks c JOIN docs d ON d.id = c.doc_id
                  WHERE NOT EXISTS (SELECT 1 FROM vectors v WHERE v.embedder = ? AND v.hash = c.hash)
                    AND NOT EXISTS (SELECT 1 FROM refused r WHERE r.embedder = ? AND r.hash = c.hash)
                    AND d.source NOT IN ({marks})"""

    def missing_vectors(self, embedder: str, limit: int = 256, skip=()) -> list[sqlite3.Row]:
        """Chunks whose text has no vector from `embedder` yet (and was not refused by it): hash, and what
        to embed. `skip`: sources searched by words only."""
        skip = list(skip)
        sql = (
            "SELECT c.hash, d.title, c.heading, c.text "
            + self._MISSING.format(marks=",".join("?" * len(skip)))
            + " GROUP BY c.hash LIMIT ?"
        )
        return self.db.execute(sql, (embedder, embedder, *skip, limit)).fetchall()

    def count_missing_vectors(self, embedder: str, skip=()) -> int:
        skip = list(skip)
        sql = "SELECT COUNT(DISTINCT c.hash) " + self._MISSING.format(marks=",".join("?" * len(skip)))
        return self.db.execute(sql, (embedder, embedder, *skip)).fetchone()[0]

    def missing_by_source(self, embedder: str, skip=()) -> dict[str, int]:
        """Passages without a vector from `embedder` (and not refused by it), per source."""
        skip = list(skip)
        sql = "SELECT d.source, COUNT(DISTINCT c.hash) " + self._MISSING.format(marks=",".join("?" * len(skip))) + " GROUP BY d.source"
        return dict(self.db.execute(sql, (embedder, embedder, *skip)).fetchall())

    def count_refused(self, embedder: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM refused WHERE embedder = ?", (embedder,)).fetchone()[0]

    def put_vectors(self, embedder: str, items: list[tuple[str, bytes]]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO vectors(embedder, hash, v) VALUES(?, ?, ?)", [(embedder, h, v) for h, v in items])

    def put_refused(self, embedder: str, items: list[tuple[str, str]]) -> None:
        now = time.time()
        self.db.executemany(
            "INSERT OR REPLACE INTO refused(embedder, hash, error, at) VALUES(?, ?, ?, ?)", [(embedder, h, e, now) for h, e in items]
        )

    def copy_vectors(self, other: Path, embedder: str) -> int:
        """Copy from another index file the vectors `embedder` made for text this index holds and has no
        vector for: the same text, embedded by the same model, is the same vector. Returns how many."""
        self.db.commit()  # ATTACH cannot run inside a transaction
        self.db.execute("ATTACH DATABASE ? AS other", (str(other),))
        try:
            row = self.db.execute("SELECT value FROM other.meta WHERE key = 'schema'").fetchone()
            if row is None or json.loads(row[0]) != SCHEMA_VERSION:
                raise ValueError("not an index of this version of ai-recall")
            n = self.db.execute(
                """INSERT OR IGNORE INTO vectors(embedder, hash, v)
                   SELECT o.embedder, o.hash, o.v FROM other.vectors o
                   WHERE o.embedder = ? AND o.hash IN (
                     SELECT c.hash FROM chunks c
                     WHERE NOT EXISTS (SELECT 1 FROM vectors x WHERE x.embedder = ? AND x.hash = c.hash))""",
                (embedder, embedder),
            ).rowcount
            self.db.commit()
            return max(n, 0)
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self.db.execute("DETACH DATABASE other")

    def vector_embedders(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT embedder FROM vectors")]

    def drop_vectors_except(self, embedder: str) -> int:
        """Forget the vectors of other embedders: once the new set is complete, they are dead weight."""
        n = self.db.execute("DELETE FROM vectors WHERE embedder != ?", (embedder,)).rowcount
        self.db.execute("DELETE FROM refused WHERE embedder != ?", (embedder,))
        return n

    def drop_orphan_vectors(self) -> int:
        """Vectors of text no chunk has any more (a file edited 50 times leaves 49)."""
        n = self.db.execute("DELETE FROM vectors WHERE hash NOT IN (SELECT hash FROM chunks)").rowcount
        self.db.execute("DELETE FROM refused WHERE hash NOT IN (SELECT hash FROM chunks)")
        return n

    def vector_rows(self, embedder: str):
        """chunk id, source, time and vector of every chunk that has one from `embedder`."""
        return self.db.execute(
            """SELECT c.id, d.source, d.time, v.v FROM chunks c JOIN docs d ON d.id = c.doc_id
               JOIN vectors v ON v.embedder = ? AND v.hash = c.hash""",
            (embedder,),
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
                  WHERE {" AND ".join(where)} ORDER BY rank, c.id LIMIT ?"""
        # an error goes up: the engine turns it into a warning, so "no results" never means "did not look"
        return [(r[0], r[1]) for r in self.db.execute(sql, (*args, limit))]

    def _filters(self, sources, since, until) -> tuple[list[str], list]:
        where, args = [], []
        if sources:
            where.append(f"d.source IN ({','.join('?' * len(sources))})")
            args += list(sources)
        if since is not None:
            where.append("d.time >= ?")
            args.append(since)
        if until is not None:
            where.append("d.time < ?")
            args.append(until)
        return where, args

    def named(self, name: str, sources=None, since=None, until=None) -> list[tuple[int, bool]]:
        """The first passage of every document whose title or alias is `name` (as `name_key` makes it), and
        whether it was by an alias: titles first, then aliases, then in the order they were indexed."""
        where, args = self._filters(sources, since, until)
        sql = f"""SELECT c.id, MIN(n.alias) AS alias FROM names n JOIN docs d ON d.id = n.doc_id
                  JOIN chunks c ON c.doc_id = d.id AND c.ord = 1
                  WHERE {" AND ".join(["n.name = ?", *where])} GROUP BY d.id ORDER BY alias, d.id"""
        return [(r[0], bool(r[1])) for r in self.db.execute(sql, (name, *args))]

    def first_chunk(self, source: str, key: str, sources=None, since=None, until=None) -> int | None:
        """The first passage of one document, when it is indexed and passes the filters."""
        where, args = self._filters(sources, since, until)
        sql = f"""SELECT c.id FROM docs d JOIN chunks c ON c.doc_id = d.id AND c.ord = 1
                  WHERE {" AND ".join(["d.source = ? AND d.key = ?", *where])}"""
        row = self.db.execute(sql, (source, key, *args)).fetchone()
        return row[0] if row else None

    def has_names(self) -> bool:
        return self.db.execute("SELECT 1 FROM names LIMIT 1").fetchone() is not None

    def words_like(self, term: str, low: int, high: int) -> list[tuple[str, int]]:
        """Words of the index that start like `term` and are `low` to `high` letters long, with how many
        passages hold each: the candidates for a misspelled word."""
        return [
            (r[0], r[1])
            for r in self.db.execute(
                "SELECT term, doc FROM chunks_vocab WHERE term >= ? AND term < ? AND length(term) BETWEEN ? AND ?",
                (term[0], term[0] + "\U0010ffff", low, high),
            )
        ]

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
            """SELECT c.*, d.source, d.key, d.title, d.time, d.uri, d.kind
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
