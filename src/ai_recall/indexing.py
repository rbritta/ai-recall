"""Bringing the index up to date: what `Recall.sync` does, source by source, then the embedding."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field

from .chunking import CHUNKER_VERSION, chunk_text
from .config import ConfigError
from .embedders import EmbedderError, to_blob
from .search import breadcrumb, name_key
from .sources import fingerprint
from .store import Busy


@dataclass
class SyncReport:
    added: int = 0
    changed: int = 0
    removed: int = 0
    unchanged: int = 0
    chunks: int = 0
    embedded: int = 0
    copied: int = 0  # vectors copied from the index files in `vectors_from`, not embedded
    missing_vectors: int = 0
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # what was left out on purpose, and why
    seconds: float = 0.0
    totals: dict = field(default_factory=dict)  # per source, after the sync: {"docs": n, "passages": n}

    def __str__(self):
        s = f"{self.added} added, {self.changed} changed, {self.removed} removed, {self.unchanged} unchanged; {self.chunks} chunks written, {self.embedded} embedded"
        if self.copied:
            s += f", {self.copied} vectors copied"
        if self.missing_vectors:
            s += f"; {self.missing_vectors} still without a vector"
        s += f" ({self.seconds:.1f}s)"
        return s

    def to_dict(self) -> dict:
        """The report for a program (`sync --json`, the HTTP server): every count, the errors and notes,
        and what each source holds after the sync."""
        return {
            "ok": not self.errors,
            "added": self.added,
            "changed": self.changed,
            "removed": self.removed,
            "unchanged": self.unchanged,
            "chunks_written": self.chunks,
            "embedded": self.embedded,
            "vectors_copied": self.copied,
            "missing_vectors": self.missing_vectors,
            "errors": list(self.errors),
            "notes": list(self.notes),
            "seconds": round(self.seconds, 3),
            "sources": {name: dict(t) for name, t in self.totals.items()},
        }


def embed_text(title: str, heading: str, text: str) -> str:
    """What is embedded for a chunk: its text, with the document title and heading path in front."""
    head = breadcrumb(title, heading)
    return f"{head}\n{text}" if head else text


def text_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()


class Indexing:
    """The sync half of `Recall`: it reads the sources into the index and embeds what has no vector."""

    def sync(self, only: list[str] | None = None, prune: bool = False, embed: bool = True, wait: float = 60.0) -> SyncReport:
        """Bring the index up to date. A source that fails (a bad record, a locked database, a plugin's bug)
        is an error in the report, and the others go on."""
        t0 = time.time()
        rep = SyncReport()
        unknown = [n for n in only or () if n not in self.sources]
        if unknown:
            raise ValueError(f"unknown sources: {', '.join(unknown)}; known: {', '.join(self.sources) or 'none'}")
        try:
            with self.store.writer(wait):
                self._sync(only, prune, embed, rep)
        except Busy as e:
            rep.errors.append(str(e))
        rep.totals = {name: {"docs": s["docs"], "passages": s["chunks"]} for name, s in self.store.stats().items() if name in self.sources}
        rep.seconds = time.time() - t0
        return rep

    def _sync(self, only, prune, embed, rep) -> None:
        store = self.store
        if self.embedder.enabled and store.get_meta("embedder") != self.embedder.id:
            if store.vector_embedders() and self.embedder.id not in store.vector_embedders():
                self.log(f"embedder changed to {self.embedder.id}: every passage is embedded again; the old vectors stay until then")
            store.set_meta("embedder", self.embedder.id)
            store.commit()
        changed_before = rep.added + rep.changed + rep.removed
        for name, src in self.sources.items():
            if only and name not in only:
                continue
            if src.live:
                continue
            try:
                self._sync_source(name, src, rep, prune)
            except Exception as e:
                store.db.rollback()
                known = isinstance(e, (ConfigError, OSError))
                rep.errors.append(f"{name}: {e}" if known else f"{name}: {type(e).__name__}: {e}")
        if prune:
            for name in set(store.stats()) - set(self.sources):
                rep.removed += store.delete_source(name)
                store.bump()
                store.commit()
        if rep.added + rep.changed + rep.removed > changed_before:
            store.drop_orphan_vectors()
            store.commit()
        if self.embedder.enabled and self.vectors_from:
            self._copy_vectors(rep)
        if embed and self.embedder.enabled:
            self._embed_missing(rep)
        if self.embedder.enabled:
            eid = self.embedder.id
            rep.missing_vectors = store.count_missing_vectors(eid, self.words_only)
            refused = store.count_refused(eid)
            if refused:
                rep.notes.append(f"{refused} passage(s) refused by the embedder: they are searched by words only")
            # the new model's set is complete: the old model's vectors are dead weight now
            if not rep.missing_vectors and any(e != eid for e in store.vector_embedders()):
                store.drop_vectors_except(eid)
                store.bump()
                store.commit()

    def shape(self, name) -> str:
        """What, besides the documents themselves, decides what a source's passages are: its settings, the
        passage size and the chunker. When it changes, every document of the source is read again."""
        settings = {k: v for k, v in self.sources[name].config.items() if k not in ("embed", "join", "weight")}
        return fingerprint(json.dumps(settings, sort_keys=True, default=str), self.max_chars, CHUNKER_VERSION)

    @staticmethod
    def names(src, doc) -> list[tuple[str, bool]]:
        """What an exact query finds this document by: its title and aliases, when its source says `exact`
        (which `aliases` turns on), or when the document carries aliases of its own."""
        cfg = getattr(src, "config", None) or {}
        if cfg.get("window") or not cfg.get("exact", bool(cfg.get("aliases")) or bool(doc.aliases)):
            return []  # a window's title is its chat's name, shared by every window of it: not a name of one
        out = {}
        for text, alias in [(doc.title, False)] + [(a, True) for a in doc.aliases]:
            key = name_key(text)
            if key and key not in out:
                out[key] = alias
        return list(out.items())

    def _sync_source(self, name, src, rep, prune=False):
        store = self.store
        known = store.fingerprints(name)
        shape = self.shape(name)
        same_shape = store.get_meta(f"shape:{name}") == shape
        seen = set()
        changes = 0
        unreadable = []
        found = 0
        for key, fp in src.scan():
            found += 1
            seen.add(key)
            if fp is not None and same_shape and known.get(key) == fp:
                rep.unchanged += 1
                continue
            doc, why = None, "cannot be looked at"
            if fp is not None:
                try:
                    doc = src.load(key)
                except OSError as e:
                    fp, why = None, e.strerror or type(e).__name__
            if fp is None:
                # there but not readable now (locked by another process, say): what is indexed stays
                unreadable.append(f"{key} ({why})")
                if key in known:
                    rep.unchanged += 1
                else:
                    seen.discard(key)
                continue
            if doc is None:
                # it can no longer be read as text (it turned binary, say): what it said must not stay searchable
                seen.discard(key)
                if key not in known:
                    rep.notes.append(f"{name}: {key} left out (not text)")
                continue
            chunks = chunk_text(doc.text, doc.kind, self.max_chars)
            hashes = [text_hash(embed_text(doc.title, c.heading, c.text)) for c in chunks]
            store.put_doc(name, doc, chunks, hashes, self.names(src, doc))
            rep.chunks += len(chunks)
            if key in known:
                rep.changed += 1
            else:
                rep.added += 1
            changes += 1
            if changes % 200 == 0:
                store.bump()
                store.commit()
        if unreadable:
            more = f" and {len(unreadable) - 3} more" if len(unreadable) > 3 else ""
            rep.errors.append(f"{name}: could not read {', '.join(unreadable[:3])}{more}; what was indexed stays")
        if known and not found and not prune and not getattr(src, "too_old", 0):
            # a folder that comes back empty is more often a drive not mounted than a source emptied on purpose
            rep.errors.append(f"{name}: found nothing, so its {len(known)} documents stay (sync --prune drops them)")
            seen = set(known)
        gone = [k for k in known if k not in seen]
        if gone:
            store.delete_docs(name, gone)
            rep.removed += len(gone)
            changes += len(gone)
        for note in getattr(src, "notes", lambda: [])():
            rep.notes.append(f"{name}: {note}")
        if not found and not known:
            rep.notes.append(f"{name}: no documents (check its path and patterns)")
        store.set_meta(f"shape:{name}", shape)
        if changes:
            store.bump(vectors=name not in self.words_only)
        store.commit()

    def _copy_vectors(self, rep):
        """Before embedding, the vectors other indexes already have for the same text from the same model
        (`vectors_from`): a copy costs nothing, a passage embedded on a CPU costs a third of a second."""
        own = self.store.path.resolve()
        for given, path in self.vectors_from:
            if path.resolve() == own:
                continue
            if not path.is_file():
                rep.notes.append(f"vectors_from {given}: no such file, nothing copied")
                continue
            try:
                n = self.store.copy_vectors(path, self.embedder.id)
            except (sqlite3.DatabaseError, ValueError) as e:
                rep.notes.append(f"vectors_from {given}: nothing copied ({e})")
                continue
            if n:
                rep.copied += n
                self.store.bump()
                self.store.commit()

    def _embed_missing(self, rep):
        store, eid = self.store, self.embedder.id
        total = store.count_missing_vectors(eid, self.words_only)
        done = 0
        while True:
            rows = store.missing_vectors(eid, limit=max(self.embedder.batch * 4, 64), skip=self.words_only)
            if not rows:
                break
            try:
                made, refused = self._embed_rows(rows)
            except EmbedderError as e:  # down, slow, or answering nonsense: every batch would fail the same way
                rep.errors.append(f"embedder: {e}")
                break
            store.put_vectors(eid, [(r["hash"], to_blob(v)) for r, v in made])
            store.put_refused(eid, refused)
            store.bump()
            store.commit()
            done += len(rows)
            rep.embedded += len(made)
            if total > 500:
                self.log(f"embedded {done}/{max(total, done)}")  # another writer can add texts meanwhile

    def _embed_rows(self, rows) -> tuple[list, list]:
        """(row, vector) for what the embedder took, (hash, error) for what it refused. A batch it refuses
        (one text too long for it, say) is halved until the refused texts are alone, so the rest go on."""
        try:
            vecs = self.embedder.embed([embed_text(r["title"], r["heading"], r["text"]) for r in rows])
            return list(zip(rows, vecs)), []
        except EmbedderError as e:
            if not e.per_input:
                raise
            if len(rows) == 1:
                return [], [(rows[0]["hash"], str(e))]
        half = len(rows) // 2
        a, b = self._embed_rows(rows[:half]), self._embed_rows(rows[half:])
        return a[0] + b[0], a[1] + b[1]
