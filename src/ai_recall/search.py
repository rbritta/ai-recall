"""Search: by words, by meaning, or both fused, with every hit citable.

- keyword: SQLite FTS5 with BM25. Each term is quoted and the terms are OR-ed, so a query in plain
  language works; "quoted phrases" stay phrases. Accents are folded.
- semantic: the query's vector against every chunk's vector (a dot product of unit vectors).
- hybrid (the default): both lists, plus every live source's own list, fused by score: each list's
  scores are standardized (z-scores) and weighted, alpha for meaning (and live sources), 1 - alpha for
  words. Min-max (convex) and rank fusion (RRF) are there too; the evals in the README compare them.

At most `per_doc` chunks of one document come first; its other chunks come after everything else, so one
long file does not fill the page and nothing found is thrown away. A passage whose every line already came
in a better hit is folded into it (`also`), so the page is not spent twice on the same text.

Before all of them, when the index has them: the document a query was taught to find (taught.py), then the
documents whose title or alias is the query itself. Each hit says `why` it came: "taught", "name", "alias",
"all words", "some words", "typo" or "meaning".
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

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


def name_key(s: str) -> str:
    """A name as compared for an exact match: folded, its words joined by one space. "Coffee, Filtered" and
    "coffee filtered" are the same name; "coffee" is not "coffee filtered"."""
    return " ".join(TOKEN.findall(fold(s or "")))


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


def fts_query(query: str, drop: set[str] | frozenset = frozenset(), add=()) -> str:
    """The FTS5 MATCH for a query: phrases and terms OR-ed, without the terms in `drop`, with the terms in
    `add` (a misspelled word's correction)."""
    phrases, terms = query_terms(query)
    parts = [f'"{p}"' for p in phrases] + [f'"{t}"' for t in terms if t not in drop]
    parts += [f'"{t}"' for t in dict.fromkeys(add) if t not in terms]
    return " OR ".join(parts)


def why_words(terms: list[str], fixes: dict[str, str], text: str) -> str:
    """Why a passage came, by the words it shares with the query: "all words", "typo" (all of them, some
    only as a misspelled word's correction), "some words", or "meaning" (none: search by meaning, or a live
    source, found it)."""
    have = set(TOKEN.findall(fold(text)))
    plain = [t for t in terms if t in have]
    fixed = [t for t in terms if t not in have and fixes.get(t) in have]
    if terms and len(plain) == len(terms):
        return "all words"
    if fixed and len(plain) + len(fixed) == len(terms):
        return "typo"
    return "some words" if plain or fixed else "meaning"


def edit_distance(a: str, b: str, limit: int) -> int:
    """Edits (insert, delete, replace, swap two neighbours) from `a` to `b`; limit + 1 once past `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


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
    if REF_FRAGMENT.search(key):
        # a key that ends like a fragment (a permalink "...#L10") needs one of its own, or it would be read as one
        return f"{base}#c{ord_ or 1}"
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
    also: list = field(default_factory=list)  # refs of later hits whose every line this one already shows
    folded: list = field(default_factory=list, repr=False)  # those hits, for an eval to credit
    why: str = ""  # taught, name, alias, all words, some words, typo or meaning

    def to_dict(self, with_text: bool = True) -> dict:
        d = {
            "ref": self.ref,
            "source": self.source,
            "key": self.key,
            "title": self.title,
            "heading": self.heading,
            "location": self.location,
            "time": iso(self.time),
            "uri": self.uri,
            "score": round(self.score, 6),
            "ranks": self.ranks,
            "scores": self.scores,
            "snippet": self.snippet,
        }
        if self.also:
            d["also"] = list(self.also)
        if self.why:
            d["why"] = self.why
        if with_text:
            d["text"] = self.text
        return d


HEADING_LINE = re.compile(r"^\s{0,3}#{1,6}\s")


def passage_lines(text: str) -> list[str]:
    """The lines that say something, as compared for repeats: whitespace collapsed, case folded, without
    markdown headings (the same "## Notes" heads many documents, and the breadcrumb already says it)."""
    out = []
    for ln in text.splitlines():
        if not WORD.search(ln) or HEADING_LINE.match(ln):
            continue
        out.append(" ".join(ln.split()).casefold())
    return out


class VectorIndex:
    """One embedder's vectors in memory, reloaded when what search by meaning reads changes.

    float32 (the default) costs 4 KB a passage at 1,024 dimensions and the dot product runs at BLAS
    speed; float16 halves the memory, and each search converts the vectors in blocks, which is about 20
    times slower (scripts/bench.py). The index stores float16 either way."""

    BLOCK = 16384

    def __init__(self, dtype: str = "float32"):
        if dtype not in ("float32", "float16"):
            raise ValueError('search: vectors must be "float32" or "float16"')
        self.dtype = np.float32 if dtype == "float32" else np.float16
        self.loaded = None  # (embedder, vector generation)
        self.ids = np.zeros(0, dtype=np.int64)
        self.sources = np.zeros(0, dtype=object)
        self.times = np.zeros(0, dtype=np.float64)
        self.matrix = None

    def ensure(self, store, embedder: str) -> None:
        want = (embedder, store.vector_generation())
        if want == self.loaded:
            return
        ids, sources, times, blobs, size = [], [], [], [], None
        for cid, source, t, blob in store.vector_rows(embedder):
            if size is None:
                size = len(blob)
            if len(blob) != size:
                continue
            ids.append(cid)
            sources.append(source)
            times.append(math.nan if t is None else t)
            blobs.append(blob)
        self.ids = np.asarray(ids, dtype=np.int64)
        self.sources = np.asarray(sources, dtype=object)
        self.times = np.asarray(times, dtype=np.float64)
        self.matrix = None
        if blobs:
            m = np.frombuffer(b"".join(blobs), dtype=np.float16).reshape(len(blobs), -1)
            self.matrix = m.astype(self.dtype) if self.dtype != np.float16 else m
        self.loaded = want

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
        rows = np.flatnonzero(mask)
        if not len(rows):
            return []
        q = qvec.astype(np.float32)
        # float16 is converted block by block, which costs more than the product: a filter that keeps few
        # rows converts only those. float32 is faster whole than copied out (the copy costs more than BLAS)
        subset = self.matrix.dtype == np.float16 and len(rows) < n // 2
        matrix = self.matrix[rows] if subset else self.matrix
        if matrix.dtype == np.float32:
            scores = matrix @ q
        else:
            scores = np.empty(matrix.shape[0], dtype=np.float32)
            for at in range(0, matrix.shape[0], self.BLOCK):
                scores[at : at + self.BLOCK] = matrix[at : at + self.BLOCK].astype(np.float32) @ q
        if not subset:
            scores[~mask] = -np.inf
            rows = np.arange(n)
        limit = min(limit, len(scores) if subset else int(mask.sum()))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.lexsort((top, -scores[top]))]  # equal scores: the lower row first, on any machine
        return [(int(self.ids[rows[i]]), float(scores[i])) for i in top]


FUSIONS = ("zscore", "convex", "rrf")


def fuse(
    lists: dict[str, list], method: str = "zscore", weights: dict[str, float] | None = None, rrf_k: float = RRF_K
) -> tuple[dict, dict]:
    """Fuse ranked lists of (item, score), best first: item -> fused score, and item -> {list: rank}.
    Each list's normalized scores are summed with the list's weight (1 when it has none).

    zscore (the default): each list's scores become standard scores over what it returned; an item a list
    did not return gets that list's lowest. A list that found one item, or tied items, has no spread to
    standardize by: what it found gets +1 and what it did not -1, as with a list of two. The z-score sees
    the shape of a list, not its level: a list with a clear winner weighs that winner more than a list
    of near ties does, but a uniformly weak list looks like a uniformly strong one.
    convex: min-max normalization instead; it stretches every list to 0..1, flat or not.
    rrf: Reciprocal Rank Fusion, 1 / (rrf_k + rank); it ignores scores, so an item that is mediocre in
    two lists can beat the best of a single list.
    """
    if method not in FUSIONS:
        raise ValueError(f"fusion must be one of {', '.join(FUSIONS)}, not {method!r}")
    weights = weights or {}
    norm: dict[str, dict] = {}
    floor: dict[str, float] = {}
    ranks: dict = {}
    for name, items in lists.items():
        if not items:
            continue
        vals = np.asarray([s for _, s in items], dtype=np.float64)
        if method == "rrf":
            got = [1.0 / (rrf_k + r) for r in range(1, len(items) + 1)]
            low = 0.0
        elif method == "convex":
            lo, hi = vals.min(), vals.max()
            got = list((vals - lo) / (hi - lo)) if hi > lo else [1.0] * len(items)
            low = 0.0
        else:
            sd = vals.std()
            if sd > 1e-12 * max(1.0, abs(vals.mean())):
                got = list((vals - vals.mean()) / sd)
                low = min(got)
            else:
                got, low = [1.0] * len(items), -1.0
        norm[name] = {item: g for (item, _), g in zip(items, got)}
        floor[name] = low
        for rank, (item, _) in enumerate(items, 1):
            ranks.setdefault(item, {})[name] = rank
    scores = {}
    for item in ranks:
        scores[item] = sum(weights.get(name, 1.0) * by_item.get(item, floor[name]) for name, by_item in norm.items())
    return scores, ranks
