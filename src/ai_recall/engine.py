"""Recall: the configuration, the index, the embedder and the sources, behind four calls.

from ai_recall import Recall
r = Recall.from_config("recall.toml")
r.sync()                                   # bring the index up to date
for hit in r.search("how do we rotate the keys"):
    print(hit.ref, hit.snippet)
print(r.open(hit.ref)["text"])
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
from dataclasses import dataclass, field

import json

from .chunking import CHUNKER_VERSION, MAX_CHARS, chunk_text
from .config import Config, ConfigError, load_config
from .embedders import EmbedderError, make_embedder, to_blob
from .search import MODES, Hit, VectorIndex, breadcrumb, common_terms, fts_query, fuse, iso, make_ref, parse_ref, query_terms, snippet
from .sources import Document, fingerprint, make_source
from .store import Busy, Store
from .times import parse_when


@dataclass
class SyncReport:
    added: int = 0
    changed: int = 0
    removed: int = 0
    unchanged: int = 0
    chunks: int = 0
    embedded: int = 0
    missing_vectors: int = 0
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # what was left out on purpose, and why
    seconds: float = 0.0

    def __str__(self):
        s = f"{self.added} added, {self.changed} changed, {self.removed} removed, {self.unchanged} unchanged; {self.chunks} chunks written, {self.embedded} embedded"
        if self.missing_vectors:
            s += f"; {self.missing_vectors} still without a vector"
        s += f" ({self.seconds:.1f}s)"
        return s


class NotFound(LookupError):
    pass


def embed_text(title: str, heading: str, text: str) -> str:
    """What is embedded for a chunk: its text, with the document title and heading path in front."""
    head = breadcrumb(title, heading)
    return f"{head}\n{text}" if head else text


def text_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()


class Recall:
    def __init__(self, config: Config, log=None):
        self.config = config
        self.log = log or (lambda msg: print(msg, file=sys.stderr))
        self.store = Store(config.index)
        self.embedder = make_embedder(config.embedder, config.root)
        self.sources = {}
        for s in config.sources:
            self.sources[s["name"]] = make_source(s, config.root)
            if s.get("join") not in (None, "keyword", "semantic"):
                raise ConfigError(f'source {s["name"]!r}: join must be "keyword" or "semantic"')
            if not isinstance(s.get("embed", True), bool):
                raise ConfigError(f"source {s['name']!r}: embed must be true or false")
        # sources searched by words only (logs, say): their passages are never embedded
        self.words_only = [s["name"] for s in config.sources if s.get("embed") is False]
        self.max_chars = int(config.search.get("max_chars", MAX_CHARS))
        self.per_doc = int(config.search.get("per_doc", 2))
        self.common_share = float(config.search.get("common_share", 0.15))
        self.fusion = config.search.get("fusion", "zscore")
        if self.fusion not in ("zscore", "convex", "rrf"):
            raise ConfigError('search: fusion must be "zscore", "convex" or "rrf"')
        self.alpha = float(config.search.get("alpha", 0.6))  # measured: README, "What the evals show"
        self.vectors = VectorIndex()

    @classmethod
    def from_config(cls, path=None, **kw) -> "Recall":
        return cls(load_config(path), **kw)

    def close(self):
        self.store.close()

    # sync -----------------------------------------------------------------------------------------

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
        rep.seconds = time.time() - t0
        return rep

    def _sync(self, only, prune, embed, rep) -> None:
        store = self.store
        if self.embedder.enabled and store.get_meta("embedder") != self.embedder.id:
            if store.get_meta("embedder") is not None:
                self.log(f"embedder changed to {self.embedder.id}: every vector will be made again")
            store.clear_vectors()
            store.set_meta("embedder", self.embedder.id)
            store.bump()
            store.commit()
        for name, src in self.sources.items():
            if only and name not in only:
                continue
            if src.live:
                continue
            try:
                self._sync_source(name, src, rep)
            except Exception as e:
                store.db.rollback()
                known = isinstance(e, (ConfigError, OSError))
                rep.errors.append(f"{name}: {e}" if known else f"{name}: {type(e).__name__}: {e}")
        if prune:
            for name in set(store.stats()) - set(self.sources):
                rep.removed += store.delete_source(name)
                store.bump()
                store.commit()
        if embed and self.embedder.enabled:
            self._embed_missing(rep)
        rep.missing_vectors = store.count_missing_vectors(self.words_only) if self.embedder.enabled else 0

    def shape(self, name) -> str:
        """What, besides the documents themselves, decides what a source's passages are: its settings, the
        passage size and the chunker. When it changes, every document of the source is read again."""
        settings = {k: v for k, v in self.sources[name].config.items() if k not in ("embed", "join", "weight")}
        return fingerprint(json.dumps(settings, sort_keys=True, default=str), self.max_chars, CHUNKER_VERSION)

    def _sync_source(self, name, src, rep):
        store = self.store
        known = store.fingerprints(name)
        shape = self.shape(name)
        same_shape = store.get_meta(f"shape:{name}") == shape
        seen = set()
        changes = 0
        for key, fp in src.scan():
            seen.add(key)
            if same_shape and known.get(key) == fp:
                rep.unchanged += 1
                continue
            doc = src.load(key)
            if doc is None:
                # it can no longer be read as text (it turned binary, say): what it said must not stay searchable
                seen.discard(key)
                if key not in known:
                    rep.notes.append(f"{name}: {key} left out (not text)")
                continue
            chunks = chunk_text(doc.text, doc.kind, self.max_chars)
            hashes = [text_hash(embed_text(doc.title, c.heading, c.text)) for c in chunks]
            store.put_doc(name, doc, chunks, hashes)
            rep.chunks += len(chunks)
            if key in known:
                rep.changed += 1
            else:
                rep.added += 1
            changes += 1
            if changes % 200 == 0:
                store.bump()
                store.commit()
        gone = [k for k in known if k not in seen]
        if gone:
            store.delete_docs(name, gone)
            rep.removed += len(gone)
            changes += len(gone)
        for note in getattr(src, "notes", lambda: [])():
            rep.notes.append(f"{name}: {note}")
        if not seen:
            rep.notes.append(f"{name}: no documents (check its path and patterns)")
        store.set_meta(f"shape:{name}", shape)
        if changes:
            store.bump()
        store.commit()

    def _embed_missing(self, rep):
        store = self.store
        total = store.count_missing_vectors(self.words_only)
        done = 0
        while True:
            rows = store.missing_vectors(limit=max(self.embedder.batch * 4, 64), skip=self.words_only)
            if not rows:
                break
            texts = [embed_text(r["title"], r["heading"], r["text"]) for r in rows]
            try:
                vecs = self.embedder.embed(texts)
            except EmbedderError as e:
                rep.errors.append(f"embedder: {e}")
                break
            store.put_vectors([(r["hash"], to_blob(v)) for r, v in zip(rows, vecs)])
            store.bump()
            store.commit()
            done += len(rows)
            rep.embedded += len(rows)
            if total > 500:
                self.log(f"embedded {done}/{max(total, done)}")  # another writer can add texts meanwhile

    # search ---------------------------------------------------------------------------------------

    def search(self, query: str, k: int = 8, mode: str = "hybrid", sources=None, since=None, until=None, per_doc=None, pool: int = 50):
        """The best `k` hits. Returns (hits, warnings): a live source or embedder that fails is a warning."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        query = (query or "").strip()
        if not query:
            return [], []
        if sources:
            unknown = [s for s in sources if s not in self.sources]
            if unknown:
                raise ValueError(f"unknown sources: {', '.join(unknown)}; known: {', '.join(self.sources) or 'none'}")
        t_since, t_until = parse_when(since), parse_when(until, end=True)
        wanted = [n for n in self.sources if not sources or n in sources]
        indexed = [n for n in wanted if not self.sources[n].live]
        live = [n for n in wanted if self.sources[n].live]
        per_doc = self.per_doc if per_doc is None else per_doc
        lists: dict[str, list] = {}
        warnings: list[str] = []
        live_docs: dict = {}
        if indexed and mode in ("keyword", "hybrid"):
            _, terms = query_terms(query)
            counts, total = self.store.term_counts(terms)
            match = fts_query(query, common_terms(terms, counts, total, self.common_share))
            if match:
                lists["keyword"] = [(("c", cid), -bm25) for cid, bm25 in self.store.keyword(match, pool, indexed, t_since, t_until)]
        # a words-only source is left out even when its passages have vectors (from before it was words-only)
        by_meaning = [n for n in indexed if n not in self.words_only]
        if by_meaning and mode in ("semantic", "hybrid"):
            if not self.embedder.enabled:
                if mode == "semantic":
                    raise ValueError("search by meaning needs an embedder: set [embedder] in the config")
            else:
                try:
                    q = self.embedder.embed([query], query=True)[0]
                    self.vectors.ensure(self.store)
                    lists["semantic"] = [(("c", cid), cos) for cid, cos in self.vectors.search(q, pool, by_meaning, t_since, t_until)]
                except EmbedderError as e:
                    if mode == "semantic":
                        raise
                    warnings.append(f"by meaning skipped: {e}")
        if mode == "hybrid":
            for name in live:
                # a live source is someone else's service: whatever it does, it never sinks the search
                try:
                    items, bad = self._live_items(name, self.sources[name].search(query, pool, t_since, t_until), live_docs)
                except Exception as e:
                    warnings.append(f"{name}: the live source failed ({type(e).__name__}); the search went on without it")
                    self.log(f"{name}: {type(e).__name__}: {e}")
                    continue
                if bad:
                    warnings.append(f"{name}: {bad} result(s) left out, not a document with a finite score")
                # a live source whose scores are on the same scale as one of ours (the same embedding model,
                # say) joins that list, so its scores compete with ours directly instead of being normalized
                # apart: a weak list of its own would otherwise get a top z-score of its own
                join = self.sources[name].config.get("join")
                if join and join in lists:
                    lists[join] = sorted(lists[join] + items, key=lambda x: -x[1])
                else:
                    lists[name] = items
        scores, ranks = fuse(lists, self.fusion, self.weights([n for n in live if n in lists]))
        hits, per = [], {}
        for item in sorted(scores, key=lambda i: -scores[i]):
            hit = self._hit(item, live_docs, query, scores[item], ranks[item])
            if hit is None:
                continue
            doc_id = (hit.source, hit.key)
            if per_doc and per.get(doc_id, 0) >= per_doc:
                continue
            per[doc_id] = per.get(doc_id, 0) + 1
            hits.append(hit)
            if len(hits) >= k:
                break
        return hits, warnings

    @staticmethod
    def _live_items(name, found, live_docs) -> tuple[list, int]:
        """A live source's answer as fusion items: anything that is not a (Document, finite score) is left out."""
        items, bad = [], 0
        for entry in found or []:
            try:
                doc, score = entry
                score = float(score)
                if not isinstance(doc, Document) or not math.isfinite(score) or not doc.key or not doc.text:
                    raise ValueError
            except (TypeError, ValueError):
                bad += 1
                continue
            item = ("l", name, doc.key)
            live_docs[item] = doc
            items.append((item, score))
        return items, bad

    def weights(self, live) -> dict[str, float]:
        """Each list's weight in the fusion: alpha for meaning, 1 - alpha for words, and a live source's own
        `weight` when it sets one (a live source that searches by words wants 1 - alpha), alpha otherwise."""
        w = {"keyword": 1 - self.alpha, "semantic": self.alpha}
        for name in live:
            w[name] = float(self.sources[name].config.get("weight", self.alpha))
        return w

    def _hit(self, item, live_docs, query, score, ranks) -> Hit | None:
        if item[0] == "l":
            doc = live_docs[item]
            return Hit(
                ref=make_ref(item[1], doc.key),
                source=item[1],
                key=doc.key,
                title=doc.title,
                text=doc.text,
                snippet=snippet(doc.text, query),
                score=score,
                time=doc.time,
                uri=doc.uri,
                ranks=ranks,
            )
        row = self.store.chunk(item[1])
        if row is None:
            return None
        start, end = row["start_line"], row["end_line"]
        location = (f"L{start}" if start == end else f"L{start}-L{end}") if start else ""
        uri = row["uri"]
        if uri.startswith("file:") and start:
            uri = f"{uri}#L{start}"
        shared = bool(start) and self.store.lines_shared(row["doc_id"], start, end)
        return Hit(
            ref=make_ref(row["source"], row["key"], start, end, row["ord"], by_chunk=shared),
            source=row["source"],
            key=row["key"],
            title=row["title"],
            heading=row["heading"],
            location=location,
            text=row["text"],
            snippet=snippet(row["text"], query),
            score=score,
            time=row["time"],
            uri=uri,
            ranks=ranks,
            start_line=start,
            end_line=end,
            ord=row["ord"],
        )

    # open -----------------------------------------------------------------------------------------

    def open(self, ref: str, context: int = 1, max_chars: int = 12000) -> dict:
        """The text behind a ref: the chunk it names with `context` chunks around it, or the document
        from the start when the ref has no fragment."""
        source, key, frag = parse_ref(ref)
        src = self.sources.get(source)
        # what the configuration no longer names is not served, even while its passages wait for `sync --prune`
        if src is None:
            raise NotFound(f"{ref}: no source {source!r} in the configuration; known: {', '.join(self.sources) or 'none'}")
        if src.live:
            opener = getattr(src, "open", None)
            doc = opener(key) if callable(opener) else None
            if doc is None:
                raise NotFound(f"{ref}: the live source {source!r} cannot open it")
            text = doc.text[:max_chars]
            return {
                "ref": ref,
                "source": source,
                "key": key,
                "title": doc.title,
                "time": iso(doc.time),
                "uri": doc.uri,
                "text": text,
                "truncated": len(doc.text) > max_chars,
                "chunks": [],
            }
        d = self.store.doc(source, key)
        if d is None:
            raise NotFound(f"{ref}: not in the index")
        chunks = self.store.doc_chunks(d["id"])
        if not chunks:
            raise NotFound(f"{ref}: the document has no text")
        if frag and frag[0] == "lines":
            hit = [i for i, c in enumerate(chunks) if c["start_line"] and c["start_line"] <= frag[2] and c["end_line"] >= frag[1]]
        elif frag and frag[0] == "chunk":
            hit = [i for i, c in enumerate(chunks) if c["ord"] == frag[1]]
        else:
            hit = [0]
        if not hit:
            raise NotFound(f"{ref}: no such place in {source}:{key} (it may have changed; search again)")
        lo = max(0, hit[0] - (context if frag else 0))
        hi = min(len(chunks) - 1, hit[-1] + context) if frag else len(chunks) - 1
        parts, size, truncated = [], 0, False
        for c in chunks[lo : hi + 1]:
            if parts and size + len(c["text"]) > max_chars:
                truncated = True
                break
            parts.append(c)
            size += len(c["text"])
        out_chunks = []
        spans = [(c["start_line"], c["end_line"]) for c in chunks]
        for c in parts:
            loc = (
                (f"L{c['start_line']}" if c["start_line"] == c["end_line"] else f"L{c['start_line']}-L{c['end_line']}")
                if c["start_line"]
                else ""
            )
            out_chunks.append(
                {
                    "ref": make_ref(
                        source, key, c["start_line"], c["end_line"], c["ord"], by_chunk=spans.count((c["start_line"], c["end_line"])) > 1
                    ),
                    "location": loc,
                    "heading": c["heading"],
                    "text": c["text"],
                }
            )
        return {
            "ref": ref,
            "source": source,
            "key": key,
            "title": d["title"],
            "time": iso(d["time"]),
            "uri": d["uri"],
            "text": "\n\n".join(c["text"] for c in out_chunks),
            "truncated": truncated or hi < len(chunks) - 1,
            "chunks": out_chunks,
        }

    # sources --------------------------------------------------------------------------------------

    def list_sources(self, removed: bool = True) -> list[dict]:
        """Every configured source, and with `removed` the ones still in the index but no longer configured
        (searched and opened by nobody; `sync --prune` deletes them)."""
        stats = self.store.stats()
        out = []
        for name, src in self.sources.items():
            s = stats.get(name, {})
            out.append(
                {
                    "name": name,
                    "kind": src.kind if hasattr(src, "kind") else "python",
                    "live": bool(src.live),
                    "where": src.describe() if hasattr(src, "describe") else "",
                    "docs": s.get("docs", 0),
                    "chunks": s.get("chunks", 0),
                    "last_indexed": iso(s.get("last_indexed")),
                }
            )
        for name in sorted(set(stats) - set(self.sources)) if removed else ():
            out.append(
                {
                    "name": name,
                    "kind": "removed from the config",
                    "live": False,
                    "where": "",
                    "docs": stats[name]["docs"],
                    "chunks": stats[name]["chunks"],
                    "last_indexed": iso(stats[name]["last_indexed"]),
                }
            )
        return out
