"""Recall: the configuration, the index, the embedder and the sources, behind four calls.

from ai_recall import Recall

r = Recall.from_config("recall.toml")
r.sync()                                            # bring the index up to date
hits, warnings = r.search("how do we rotate the keys")
for hit in hits:
    print(hit.ref, hit.snippet)
print(r.open(hits[0].ref)["text"])                  # the passage, with one around it
r.close()
"""

from __future__ import annotations

import math
import sqlite3
import sys
import time
import threading

from .chunking import MAX_CHARS
from .config import Config, as_list, load_config, resolve_path
from .embedders import EmbedderError, make_embedder
from .indexing import Indexing
from .search import (
    COMMON_SHARE,
    MODES,
    RRF_K,
    Hit,
    VectorIndex,
    common_terms,
    fts_query,
    fuse,
    iso,
    make_ref,
    parse_ref,
    passage_lines,
    query_terms,
    snippet,
)
from .sources import Document, make_source
from .store import Store
from .times import parse_when


class _Call:
    """A live source's call in a daemon thread. One that never returns cannot keep the process alive at exit
    (an executor's threads are joined there), and while it runs its source is not asked again."""

    def __init__(self, fn, *args):
        self.done = threading.Event()
        self.result = self.error = None
        threading.Thread(target=self._run, args=(fn, args), daemon=True, name="ai-recall-live").start()

    def _run(self, fn, args):
        try:
            self.result = fn(*args)
        except BaseException as e:  # whatever a plugin raises is reported, not lost in a thread
            self.error = e
        finally:
            self.done.set()


class NotFound(LookupError):
    pass


def place_uri(uri: str, start: int | None, end: int | None) -> str:
    """A document's link pointed at lines: `{start}` and `{end}` in a folder's `uri` template (a link to the
    lines on a git host), or #L for a file. Without lines, a template's line part goes."""
    if "{start}" in uri or "{end}" in uri:
        if start:
            return uri.replace("{start}", str(start)).replace("{end}", str(end or start))
        base, _, frag = uri.partition("#")
        return base if "{start}" in frag or "{end}" in frag else uri.replace("{start}", "").replace("{end}", "")
    if uri.startswith("file:") and start:
        return f"{uri}#L{start}"
    return uri


class Recall(Indexing):
    def __init__(self, config: Config, log=None):
        self.config = config
        self.log = log or (lambda msg: print(msg, file=sys.stderr))
        # everything that can refuse the configuration comes before the index is opened: nothing to close
        self.embedder = make_embedder(config.embedder, config.root)
        self.sources = {s["name"]: make_source(s, config.root) for s in config.sources}
        self.vectors = VectorIndex(config.search.get("vectors", "float32"))
        self.store = Store(config.index)
        # sources searched by words only (logs, say): their passages are never embedded
        self.words_only = [s["name"] for s in config.sources if s.get("embed") is False]
        self.max_chars = int(config.search.get("max_chars", MAX_CHARS))
        # other index files to copy vectors from before embedding: (as written, the path)
        self.vectors_from = [(p, resolve_path(config.root, p)) for p in as_list(config.embedder.get("vectors_from"))]
        search = config.search
        self.per_doc = int(search.get("per_doc", 2))
        self.common_share = float(search.get("common_share", COMMON_SHARE))
        self.fusion = search.get("fusion", "zscore")
        self.alpha = float(search.get("alpha", 0.6))  # README, "What the evals show": how it was chosen
        self.rrf_k = float(search.get("rrf_k", RRF_K))
        self.pool = int(search.get("pool", 50))
        self.fold = bool(search.get("fold", True))  # fold a passage a better hit already shows
        self._meaning_down_until = 0.0  # after the embedder fails at query time, searches skip it a while
        self._live_calls: dict[str, _Call] = {}  # the last call to each live source, maybe still running
        self._state_at = None  # what the index holds, per source; reread when the index changes
        self._state: dict = {}

    @classmethod
    def from_config(cls, path=None, **kw) -> "Recall":
        return cls(load_config(path), **kw)

    def close(self):
        self.store.close()

    def __enter__(self) -> "Recall":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # search ---------------------------------------------------------------------------------------

    def search(self, query: str, k: int = 8, mode: str = "hybrid", sources=None, since=None, until=None, per_doc=None, pool=None):
        """The best `k` hits. Returns (hits, warnings): a list that could not be had (the embedder down, a
        live source failing) is a warning, and the search goes on with the others. Warnings go to the model:
        they say what happened, and the details (addresses, paths) go to the log."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        query = (query or "").replace("\0", " ").strip()
        if not query:
            return [], []
        sources = as_list(sources)
        t_since, t_until = parse_when(since), parse_when(until, end=True)
        warnings: list[str] = []
        unknown = [s for s in sources if s not in self.sources]
        if unknown:
            # a source renamed or removed from the config (or a name a model made up) costs a warning, not
            # the search: the others are still worth an answer
            known = ", ".join(self.sources) or "none"
            sources = [s for s in sources if s in self.sources]
            if not sources:
                return [], [f"unknown source(s): {', '.join(unknown)}; nothing searched (known: {known})"]
            warnings.append(f"unknown source(s): {', '.join(unknown)}; searched the others (known: {known})")
        wanted = [n for n in self.sources if not sources or n in sources]
        indexed = [n for n in wanted if not self.sources[n].live]
        live = [n for n in wanted if self.sources[n].live]
        per_doc = self.per_doc if per_doc is None else per_doc
        pool = self.pool if pool is None else pool
        lists: dict[str, list] = {}
        live_docs: dict = {}
        if sources and mode != "hybrid" and live:
            warnings.append(f"{', '.join(live)}: a live source is searched in hybrid mode only; left out")
        if sources and mode == "semantic" and any(n in self.words_only for n in indexed):
            warnings.append(f"{', '.join(n for n in indexed if n in self.words_only)}: searched by words only; left out of semantic mode")
        never = [n for n in indexed if n not in self._index_state()["synced"]]
        if never:
            # an index nobody synced answers "no results", and the agent would take that for "nothing says so"
            warnings.append(f"{', '.join(never)}: never indexed, so not searched (run ai-recall sync)")
        if indexed and mode in ("keyword", "hybrid"):
            _, terms = query_terms(query)
            counts, total = self.store.term_counts(terms)
            match = fts_query(query, common_terms(terms, counts, total, self.common_share))
            if match:
                try:
                    lists["keyword"] = [(("c", cid), -bm25) for cid, bm25 in self.store.keyword(match, pool, indexed, t_since, t_until)]
                except sqlite3.OperationalError as e:
                    warnings.append("search by words failed on this query")
                    self.log(f"keyword search: {e} (MATCH {match!r})")
        # a words-only source is left out even when its passages have vectors (from before it was words-only)
        by_meaning = [n for n in indexed if n not in self.words_only]
        if by_meaning and mode in ("semantic", "hybrid"):
            found = self._by_meaning(query, pool, by_meaning, t_since, t_until, mode, warnings)
            if found is not None:
                lists["semantic"] = found
        if mode == "hybrid" and live:
            for name, items in self._ask_live(live, query, pool, t_since, t_until, warnings, live_docs).items():
                # a live source whose scores are on the same scale as one of ours (the same embedding model,
                # say) joins that list, so its scores compete with ours directly instead of being normalized
                # apart: a weak list of its own would otherwise get a top z-score of its own
                join = self.sources[name].config.get("join")
                if join and join in lists:
                    lists[join] = sorted(lists[join] + items, key=lambda x: -x[1])
                else:
                    lists[name] = items
        raw: dict = {}
        for name, items in lists.items():
            for item, score in items:
                raw.setdefault(item, {})[name] = round(float(score), 4)
        weights = self.weights([n for n in live if n in lists], meaning="semantic" in lists)
        scores, ranks = fuse(lists, self.fusion, weights, rrf_k=self.rrf_k)
        # at most per_doc passages of one document come first; its others come after everything else, so
        # one long file does not fill the page and nothing found is thrown away. A passage whose every line
        # a better hit already shows (a summary repeating its notes, one file copied in two places) is folded
        # into that hit and leaves its place to the next one
        hits, later, per, shown = [], [], {}, {}
        for item in sorted(scores, key=lambda i: -scores[i]):
            hit = self._hit(item, live_docs, query, scores[item], ranks[item])
            if hit is None:
                continue
            hit.scores = raw.get(item, {})
            doc_id = (hit.source, hit.key)
            per[doc_id] = per.get(doc_id, 0) + 1
            if per_doc and per[doc_id] > per_doc:
                later.append(hit)
            elif self._shown(hit, shown):
                hits.append(hit)
            if len(hits) >= k:
                break
        for hit in later:
            if len(hits) >= k:
                break
            if self._shown(hit, shown):
                hits.append(hit)
        return hits, warnings

    def _shown(self, hit, shown: dict) -> bool:
        """Whether `hit` goes on the page: False when every line of it is in a hit already there, which then
        lists it under `also`. `shown` maps each line on the page to the first hit that has it."""
        lines = passage_lines(hit.text) if self.fold else []
        if lines and all(ln in shown for ln in lines):
            owner = shown[lines[0]]
            owner.also.append(hit.ref)
            owner.folded.append(hit)
            return False
        for ln in lines:
            shown.setdefault(ln, hit)
        return True

    MEANING_DOWN = "search by meaning is unavailable right now (the embedder did not answer); these results are by words only"
    MEANING_REFUSED = "search by meaning could not take this query ({why}); these results are by words only"
    BREAK_SECONDS = 30

    def _index_state(self) -> dict:
        """Per source: documents and passages, and passages that wait for a vector. Read again only when the
        index changes, so a search pays for it once per sync, not every time."""
        eid = self.embedder.id if self.embedder.enabled else None
        at = (self.store.generation(), self.store.vector_generation(), eid)
        if at != self._state_at:
            missing = self.store.missing_by_source(eid, self.words_only) if eid else {}
            synced = {n for n in self.sources if self.store.get_meta(f"shape:{n}") is not None}
            self._state = {"synced": synced, "missing": missing}
            self._state_at = at
        return self._state

    def _by_meaning(self, query, pool, names, t_since, t_until, mode, warnings) -> list | None:
        if not self.embedder.enabled:
            if mode == "semantic":
                raise ValueError("search by meaning needs an embedder: set [embedder] in the config")
            return None
        if time.monotonic() < self._meaning_down_until:
            # it failed moments ago: another try would make every search wait out its timeout again
            if mode == "semantic":
                raise EmbedderError("the embedder failed moments ago")
            warnings.append(self.MEANING_DOWN)
            return None
        eid = self.embedder.id
        self.vectors.ensure(self.store, eid)
        if self.vectors.matrix is None and any(e != eid for e in self.store.vector_embedders()):
            msg = "search by meaning is unavailable: the index was embedded by another model (run ai-recall sync)"
            if mode == "semantic":
                raise ValueError(msg)
            warnings.append(msg + "; these results are by words only")
            return None
        try:
            q = self.embedder.embed([query], query=True)[0]
        except EmbedderError as e:
            if not e.per_input:
                self._meaning_down_until = time.monotonic() + self.BREAK_SECONDS
            self.log(f"embedder: {e}")
            if mode == "semantic":
                raise
            # a query refused (too long, or never recorded) says nothing about the next one: no pause
            warnings.append(self.MEANING_REFUSED.format(why=e.public or "the embedder refused it") if e.per_input else self.MEANING_DOWN)
            return None
        if self.vectors.matrix is not None and q.shape[0] != self.vectors.matrix.shape[1]:
            msg = (
                f"search by meaning is unavailable: the embedder now gives {q.shape[0]} dimensions and the index holds "
                f"{self.vectors.matrix.shape[1]} (a different model under the same name?)"
            )
            if mode == "semantic":
                raise ValueError(msg)
            warnings.append(msg + "; these results are by words only")
            return None
        missing = sum(self._index_state()["missing"].get(n, 0) for n in names)
        if missing:
            # a sync that has not embedded yet (or an embedder switch halfway): say what meaning did not see
            warnings.append(f"{missing} passage(s) have no vector yet, so search by meaning did not see them (run ai-recall sync)")
        return [(("c", cid), cos) for cid, cos in self.vectors.search(q, pool, names, t_since, t_until)]

    def _ask_live(self, names, query, pool, t_since, t_until, warnings, live_docs) -> dict[str, list]:
        """Every live source at once, each in a thread, under one deadline: one that hangs costs the search
        its own timeout, not the sum of all of them."""
        deadline = max(self._live_timeout(n) for n in names)
        calls = {}
        for n in names:
            last = self._live_calls.get(n)
            if last is not None and not last.done.is_set():
                # still busy with an earlier search: asking again would pile up threads behind a hung source
                warnings.append(f"{n}: the live source is still answering an earlier search; this one went on without it")
                continue
            calls[n] = self._live_calls[n] = _Call(self.sources[n].search, query, pool, t_since, t_until)
        end = time.monotonic() + deadline
        for call in calls.values():
            call.done.wait(max(0.0, end - time.monotonic()))
        out = {}
        for name, call in calls.items():
            if not call.done.is_set():
                warnings.append(f"{name}: the live source did not answer in {deadline:g} s; the search went on without it")
                continue
            # a live source is someone else's service: whatever it does, it never sinks the search
            try:
                if call.error is not None:
                    raise call.error
                items, bad = self._live_items(name, call.result, live_docs)
            except Exception as e:
                warnings.append(f"{name}: the live source failed ({type(e).__name__}); the search went on without it")
                self.log(f"{name}: {type(e).__name__}: {e}")
                continue
            if bad:
                warnings.append(f"{name}: {bad} result(s) left out, not a document with a finite score")
            out[name] = items
        return out

    LIVE_TIMEOUT = 10.0

    def _live_timeout(self, name) -> float:
        """How long a search or an open waits for a live source: its own timeout, plus a little."""
        return float(getattr(self.sources[name], "timeout", 0) or self.LIVE_TIMEOUT) + 2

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

    def weights(self, live, meaning: bool = True) -> dict[str, float]:
        """Each list's weight in the fusion: alpha for meaning, 1 - alpha for words, and a live source's own
        `weight` when it sets one (a live source that searches by words wants 1 - alpha). Without it, a live
        source weighs like meaning, or like words when there is no search by meaning: next to words alone,
        a live source has no claim to more weight than the index."""
        w = {"keyword": 1 - self.alpha, "semantic": self.alpha}
        for name in live:
            w[name] = float(self.sources[name].config.get("weight", self.alpha if meaning else 1 - self.alpha))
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
        uri = place_uri(row["uri"], start, end)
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
        from the start when the ref has no fragment. `truncated` says the text was cut to fit `max_chars`;
        `next` is the ref to open for what comes after, when there is more."""
        source, key, frag = parse_ref(ref)
        src = self.sources.get(source)
        # what the configuration no longer names is not served, even while its passages wait for `sync --prune`
        if src is None:
            raise NotFound(f"{ref}: no source {source!r} in the configuration; known: {', '.join(self.sources) or 'none'}")
        if src.live:
            opener = getattr(src, "open", None)
            if not callable(opener):
                raise NotFound(f"{ref}: the live source {source!r} cannot open it")
            deadline = self._live_timeout(source)
            call = _Call(opener, key)
            if not call.done.wait(deadline):
                raise NotFound(f"{ref}: the live source {source!r} did not answer in {deadline:g} s")
            if call.error is not None:
                self.log(f"{source}: open {key!r}: {type(call.error).__name__}: {call.error}")
                raise NotFound(f"{ref}: the live source {source!r} could not open it ({type(call.error).__name__})")
            doc = call.result
            if not isinstance(doc, Document):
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
                "next": None,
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
        want_lo = max(0, hit[0] - context) if frag else 0
        want_hi = min(len(chunks) - 1, hit[-1] + context) if frag else len(chunks) - 1
        # the passages the ref names come first; then the ones around them, one after and one before in
        # turn, while they fit: asking for more context never pushes out what was asked for
        order = list(range(hit[0] + 1, hit[-1] + 1))
        for step in range(1, max(hit[0] - want_lo, want_hi - hit[-1]) + 1):
            order += [i for i in (hit[-1] + step, hit[0] - step) if want_lo <= i <= want_hi]
        lo = hi = hit[0]
        size, truncated = len(chunks[lo]["text"]), False
        for i in order:
            if size + len(chunks[i]["text"]) > max_chars:
                truncated = True
                break
            lo, hi, size = min(lo, i), max(hi, i), size + len(chunks[i]["text"])
        parts = chunks[lo : hi + 1]
        out_chunks = []
        spans = [(c["start_line"], c["end_line"]) for c in chunks]

        def ref_of(c):
            return make_ref(
                source, key, c["start_line"], c["end_line"], c["ord"], by_chunk=spans.count((c["start_line"], c["end_line"])) > 1
            )

        after = hi + 1
        for c in parts:
            loc = (
                (f"L{c['start_line']}" if c["start_line"] == c["end_line"] else f"L{c['start_line']}-L{c['end_line']}")
                if c["start_line"]
                else ""
            )
            out_chunks.append(
                {
                    "ref": ref_of(c),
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
            "uri": place_uri(d["uri"], parts[0]["start_line"], parts[-1]["end_line"]),
            "text": "\n\n".join(c["text"] for c in out_chunks),
            "truncated": truncated,
            "next": ref_of(chunks[after]) if after < len(chunks) else None,
            "chunks": out_chunks,
        }

    # sources --------------------------------------------------------------------------------------

    def list_sources(self, removed: bool = True) -> list[dict]:
        """Every configured source, and with `removed` the ones still in the index but no longer configured
        (searched and opened by nobody; `sync --prune` deletes them)."""
        stats = self.store.stats()
        missing = self._index_state()["missing"]
        out = []
        for name, src in self.sources.items():
            s = stats.get(name, {})
            out.append(
                {
                    "name": name,
                    "kind": src.config.get("kind") or getattr(src, "kind", "python"),
                    "live": bool(src.live),
                    "where": src.describe() if hasattr(src, "describe") else "",
                    "docs": s.get("docs", 0),
                    "chunks": s.get("chunks", 0),
                    "without_vector": missing.get(name, 0),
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
                    "without_vector": 0,
                    "last_indexed": iso(stats[name]["last_indexed"]),
                }
            )
        return out
