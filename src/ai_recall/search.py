"""Search: by words, by meaning, or both fused, with every hit citable.

- keyword: SQLite FTS5 with BM25. Each term is quoted and the terms are OR-ed, so a query in plain
  language works; "quoted phrases" stay phrases. Accents are folded.
- semantic: the query's vector against every chunk's vector (a dot product of unit vectors).
- hybrid (the default): both lists, plus every live source's own list, fused by Reciprocal Rank Fusion
  (score = sum of 1 / (60 + rank)). RRF only needs ranks, so lists whose scores mean different things
  can be fused without tuning weights.

At most `per_doc` chunks of one document come back, so one long file does not fill the page.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from .embedders import from_blob

WORD = re.compile(r"\w+", re.UNICODE)
PHRASE = re.compile(r'"([^"]+)"')
REF_FRAGMENT = re.compile(r"#(?:L(\d+)(?:-L?(\d+))?|c(\d+))$")
RRF_K = 60
MODES = ("hybrid", "keyword", "semantic")


def fold(s: str) -> str:
    """Lowercase, without accents: how words are compared."""
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def fts_query(query: str) -> str:
    phrases = [p.strip() for p in PHRASE.findall(query) if p.strip()]
    rest = PHRASE.sub(" ", query)
    terms = [t for t in WORD.findall(rest) if len(t) > 1 or t.isdigit()]
    parts = [f'"{p}"' for p in phrases] + [f'"{t}"' for t in dict.fromkeys(terms)]
    return " OR ".join(parts)


def make_ref(source: str, key: str, start: int | None = None, end: int | None = None, ord_: int | None = None) -> str:
    base = f"{source}:{key}"
    if start:
        return f"{base}#L{start}" if not end or end == start else f"{base}#L{start}-L{end}"
    if ord_ and ord_ > 1:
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


def iso(t: float | None) -> str | None:
    if t is None:
        return None
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def snippet(text: str, query: str, width: int = 280) -> str:
    terms = {fold(t) for t in WORD.findall(query) if len(t) > 2}
    lines = [ln for ln in text.splitlines() if ln.strip()] or [text]
    best = 0
    if terms:
        scores = [sum(1 for t in terms if t in fold(ln)) for ln in lines]
        best = max(range(len(lines)), key=lambda i: (scores[i], -i))
    out, size = [], 0
    for ln in lines[best:]:
        out.append(" ".join(ln.split()))
        size += len(out[-1]) + 1
        if size >= width:
            break
    s = " ".join(out)
    s = s if len(s) <= width else s[: width - 3].rstrip() + "..."
    return ("... " if best > 0 else "") + s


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


def fuse(lists: dict[str, list]) -> tuple[dict, dict]:
    """Reciprocal Rank Fusion: item -> score, and item -> {list name: rank}."""
    scores: dict = {}
    ranks: dict = {}
    for name, items in lists.items():
        for rank, item in enumerate(items, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (RRF_K + rank)
            ranks.setdefault(item, {})[name] = rank
    return scores, ranks
