"""Search: by words, by meaning, or both fused, with every hit citable.

- keyword: SQLite FTS5 with BM25. Each term is quoted and the terms are OR-ed, so a query in plain
  language works; "quoted phrases" stay phrases. Accents are folded.
- semantic: the query's vector against every chunk's vector (a dot product of unit vectors).
- hybrid (the default): both lists, plus every live source's own list, fused by score: each list's
  scores are standardized (z-scores) and weighted, alpha for meaning (and live sources), 1 - alpha for
  words. Min-max (convex) and rank fusion (RRF) are there too; the evals in the README compare them.

At most `per_doc` chunks of one document come back, so one long file does not fill the page.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from .embedders import from_blob
from .times import iso

WORD = re.compile(r"\w+", re.UNICODE)
PHRASE = re.compile(r'"([^"]+)"')
REF_FRAGMENT = re.compile(r"#(?:L(\d+)(?:-L?(\d+))?|c(\d+))$")
RRF_K = 60
MODES = ("hybrid", "keyword", "semantic")


def fold(s: str) -> str:
    """Lowercase, without accents: how words are compared."""
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


TOKEN = re.compile(r"[^\W_]+", re.UNICODE)  # what FTS5's unicode61 tokenizer keeps
COMMON_SHARE = 0.15
COMMON_MIN = 5


def query_terms(query: str) -> tuple[list[str], list[str]]:
    """(phrases, terms) of a query: quoted phrases kept whole, the rest as folded tokens.

    A word the tokenizer splits ("LR-5003", "88.332-155", "snake_case") also becomes a phrase of its
    tokens: one by one they are common numbers and fragments, but in that order they are the code."""
    phrases = [p.strip() for p in PHRASE.findall(query) if p.strip()]
    rest = PHRASE.sub(" ", query)
    for word in rest.split():
        parts = TOKEN.findall(word)
        if len(parts) > 1:
            phrases.append(" ".join(fold(p) for p in parts))
    terms = [fold(t) for t in TOKEN.findall(rest) if len(t) > 1 or t.isdigit()]
    return list(dict.fromkeys(phrases)), list(dict.fromkeys(terms))


def fts_query(query: str, drop: set[str] | frozenset = frozenset()) -> str:
    """The FTS5 MATCH for a query: phrases and terms OR-ed, without the terms in `drop`."""
    phrases, terms = query_terms(query)
    parts = [f'"{p}"' for p in phrases] + [f'"{t}"' for t in terms if t not in drop]
    return " OR ".join(parts)


def common_terms(terms: list[str], counts: dict[str, int], total: int, share: float = COMMON_SHARE) -> set[str]:
    """Terms found in so many chunks that they would pull half the index into the word list ("the",
    "how", "and" in English). Measured on the index itself, so it works in any language. When every term is
    common, none is dropped: there would be nothing left to search."""
    limit = max(share * total, COMMON_MIN)
    common = {t for t in terms if counts.get(t, 0) > limit}
    return set() if common >= set(terms) else common


def make_ref(
    source: str, key: str, start: int | None = None, end: int | None = None, ord_: int | None = None, by_chunk: bool = False
) -> str:
    """source:key#L10-L24 for a passage with lines; #c3 for the third passage when it has none, or when
    its lines are shared with another passage (`by_chunk`: the parts of one long line)."""
    base = f"{source}:{key}"
    if start and not by_chunk:
        return f"{base}#L{start}" if not end or end == start else f"{base}#L{start}-L{end}"
    if ord_ and (ord_ > 1 or by_chunk):
        return f"{base}#c{ord_}"
    return base


def parse_ref(ref: str) -> tuple[str, str, tuple | None]:
    """(source, key, fragment): fragment is ("lines", start, end), ("chunk", n) or None."""
    source, sep, rest = ref.partition(":")
    if not sep or not source or not rest:
        raise ValueError(f"not a ref: {ref!r} (expected source:key, optionally #L10-L20 or #c2)")
    m = REF_FRAGMENT.search(rest)
    if not m:
        return source, rest, None
    key = rest[: m.start()]
    if m.group(3):
        return source, key, ("chunk", int(m.group(3)))
    start = int(m.group(1))
    return source, key, ("lines", start, int(m.group(2) or start))


def breadcrumb(title: str, heading: str) -> str:
    """ "Doc > Section > Sub", without repeating a title that is already the first heading."""
    if heading and (not title or heading == title or heading.startswith(title + " > ")):
        return heading
    return " > ".join(p for p in (title, heading) if p)


def snippet(text: str, query: str, width: int = 280) -> str:
    terms = {fold(t) for t in WORD.findall(query) if len(t) > 2}
    lines = [ln for ln in text.splitlines() if ln.strip()] or [text]
    # with nothing better to show, skip a leading markdown heading: the breadcrumb already says it
    best = 1 if len(lines) > 1 and lines[0].lstrip().startswith("#") else 0
    if terms:
        scores = [sum(1 for t in terms if t in fold(ln)) for ln in lines]
        if max(scores) > 0:
            best = max(range(len(lines)), key=lambda i: (scores[i], -i))
    out, size = [], 0
    for ln in lines[best:]:
        out.append(" ".join(ln.split()))
        size += len(out[-1]) + 1
        if size >= width:
            break
    s = " ".join(out)
    s = s if len(s) <= width else s[: width - 3].rstrip() + "..."
    return ("... " if best > 0 and not lines[0].lstrip().startswith("#") or best > 1 else "") + s


@dataclass
class Hit:
    ref: str
    source: str
    key: str
    title: str
    text: str
    snippet: str
    score: float
    heading: str = ""
    location: str = ""
    time: float | None = None
    uri: str = ""
    ranks: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)  # each list's own score: BM25, cosine, a live source's
    start_line: int | None = None
    end_line: int | None = None
    ord: int | None = None

    def to_dict(self, with_text: bool = True) -> dict:
        d = {
            "ref": self.ref,
            "source": self.source,
            "title": self.title,
            "heading": self.heading,
            "location": self.location,
            "time": iso(self.time),
            "uri": self.uri,
            "score": round(self.score, 6),
            "ranks": self.ranks,
            "snippet": self.snippet,
        }
        if with_text:
            d["text"] = self.text
        return d


class VectorIndex:
    """Every chunk vector in memory (float16), reloaded when the index's generation changes."""

    BLOCK = 16384

    def __init__(self):
        self.generation = -1
        self.ids = np.zeros(0, dtype=np.int64)
        self.sources = np.zeros(0, dtype=object)
        self.times = np.zeros(0, dtype=np.float64)
        self.matrix = None

    def ensure(self, store) -> None:
        g = store.generation()
        if g == self.generation:
            return
        ids, sources, times, vecs, dim = [], [], [], [], None
        for cid, source, t, blob in store.vector_rows():
            v = from_blob(blob)
            if dim is None:
                dim = v.shape[0]
            if v.shape[0] != dim:
                continue
            ids.append(cid)
            sources.append(source)
            times.append(math.nan if t is None else t)
            vecs.append(v)
        self.ids = np.asarray(ids, dtype=np.int64)
        self.sources = np.asarray(sources, dtype=object)
        self.times = np.asarray(times, dtype=np.float64)
        self.matrix = np.vstack(vecs) if vecs else None
        self.generation = g

    def search(self, qvec: np.ndarray, limit: int, sources=None, since=None, until=None) -> list[tuple[int, float]]:
        if self.matrix is None or qvec.shape[0] != self.matrix.shape[1]:
            return []
        n = self.matrix.shape[0]
        mask = np.ones(n, dtype=bool)
        if sources:
            mask &= np.isin(self.sources, list(sources))
        with np.errstate(invalid="ignore"):
            if since is not None:
                mask &= self.times >= since
            if until is not None:
                mask &= self.times < until
        if not mask.any():
            return []
        q = qvec.astype(np.float32)
        scores = np.empty(n, dtype=np.float32)
        for at in range(0, n, self.BLOCK):
            scores[at : at + self.BLOCK] = self.matrix[at : at + self.BLOCK].astype(np.float32) @ q
        scores[~mask] = -np.inf
        limit = min(limit, int(mask.sum()))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.argsort(-scores[top])]
        return [(int(self.ids[i]), float(scores[i])) for i in top]


def fuse(lists: dict[str, list], method: str = "zscore", weights: dict[str, float] | None = None) -> tuple[dict, dict]:
    """Fuse ranked lists of (item, score), best first: item -> fused score, and item -> {list: rank}.

    zscore (the default): each list's scores become standard scores over what it returned, then are
    summed with the list's weight; an item a list did not return gets that list's lowest. A list with one
    item far above the rest (an exact code) gives it a large weight, and a flat list (loose matches,
    vectors of a query that means little) gives its best items little.
    convex: min-max normalization instead; it stretches every list to 0..1, flat or not.
    rrf: Reciprocal Rank Fusion, 1 / (60 + rank) summed; it ignores scores, so an item that is mediocre
    in two lists beats one that is the best in a single list.
    """
    weights = weights or {}
    norm: dict[str, dict] = {}
    floor: dict[str, float] = {}
    ranks: dict = {}
    for name, items in lists.items():
        if not items:
            continue
        vals = np.asarray([s for _, s in items], dtype=np.float64)
        if method == "rrf":
            got = [1.0 / (RRF_K + r) for r in range(1, len(items) + 1)]
            low = 0.0
        elif method == "convex":
            lo, hi = vals.min(), vals.max()
            got = list((vals - lo) / (hi - lo)) if hi > lo else [1.0] * len(items)
            low = 0.0
        else:
            sd = vals.std()
            got = list((vals - vals.mean()) / sd) if sd > 0 else [0.0] * len(items)
            low = min(got)
        norm[name] = {item: g for (item, _), g in zip(items, got)}
        floor[name] = low
        for rank, (item, _) in enumerate(items, 1):
            ranks.setdefault(item, {})[name] = rank
    scores = {}
    for item in ranks:
        total = 0.0
        for name, by_item in norm.items():
            w = 1.0 if method == "rrf" else weights.get(name, 1.0)
            total += w * by_item.get(item, floor[name])
        scores[item] = total
    return scores, ranks
