"""How fast search is at a given size: a synthetic index of random passages, timed.

    python scripts/bench.py 100000 300000      # passages; 1,024 dimensions like bge-m3

For each size it builds an index in a temporary folder (words from a 20,000-word vocabulary with a
Zipf-like spread, random unit vectors), then times, as the median of 30 queries: loading the vectors into
memory, one search by meaning with the vectors kept as float32 (the default) and as float16, the same
with a filter that keeps a tenth of the passages (a source, a time window), and one search by words. Nothing is measured on real
data, so the numbers say what the machine does, not how good the results are.
"""

from __future__ import annotations

import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ai_recall.search import VectorIndex, fts_query  # noqa: E402
from ai_recall.store import Store  # noqa: E402

DIM = 1024
EMBEDDER = "bench"
WORDS = 20000
QUERIES = 30


def build(path: Path, n: int, rng: np.random.Generator) -> Store:
    store = Store(path)
    vocab = [f"w{i}" for i in range(WORDS)]
    weights = 1 / np.arange(1, WORDS + 1)
    weights /= weights.sum()
    docs = max(1, n // 4)
    now = time.time()
    store.db.executemany(
        "INSERT INTO docs(id, source, key, title, time, fingerprint, indexed_at) VALUES(?, ?, ?, '', ?, '', ?)",
        ((i + 1, "a" if i % 10 else "b", f"d{i}", now - i * 60, now) for i in range(docs)),
    )
    batch = 20000
    for at in range(0, n, batch):
        size = min(batch, n - at)
        words = rng.choice(len(vocab), size=(size, 60), p=weights)
        texts = [" ".join(vocab[w] for w in row) for row in words]
        vecs = rng.standard_normal((size, DIM)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        rows = [(at + i + 1, (at + i) % docs + 1, (at + i) // docs, texts[i], f"h{at + i}") for i in range(size)]
        store.db.executemany("INSERT INTO chunks(id, doc_id, ord, text, hash) VALUES(?, ?, ?, ?, ?)", rows)
        store.db.executemany("INSERT INTO chunks_fts(rowid, title, heading, text) VALUES(?, '', '', ?)", [(r[0], r[3]) for r in rows])
        store.put_vectors(EMBEDDER, [(f"h{at + i}", vecs[i].astype(np.float16).tobytes()) for i in range(size)])
        store.bump()
        store.commit()
    return store


def median_ms(fn, args) -> float:
    times = []
    for a in args:
        t0 = time.perf_counter()
        fn(a)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main(sizes: list[int]) -> int:
    rng = np.random.default_rng(7)
    print(
        "| passages | load vectors | meaning, float32 | meaning, float16 | a tenth, float32 | a tenth, float16 | words | memory, float32 |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for n in sizes:
        with tempfile.TemporaryDirectory() as tmp:
            store = build(Path(tmp) / "bench.db", n, rng)
            queries = rng.standard_normal((QUERIES, DIM)).astype(np.float32)
            queries /= np.linalg.norm(queries, axis=1, keepdims=True)
            full, half = VectorIndex("float32"), VectorIndex("float16")
            t0 = time.perf_counter()
            full.ensure(store, EMBEDDER)
            load = time.perf_counter() - t0
            half.ensure(store, EMBEDDER)
            f32 = median_ms(lambda q: full.search(q, 50), queries)
            f16 = median_ms(lambda q: half.search(q, 50), queries)
            tenth = median_ms(lambda q: full.search(q, 50, sources=["b"]), queries)
            tenth16 = median_ms(lambda q: half.search(q, 50, sources=["b"]), queries)
            words = [fts_query(f"w{a} w{b} w{c}") for a, b, c in rng.integers(50, 5000, size=(QUERIES, 3))]
            kw = median_ms(lambda m: store.keyword(m, 50), words)
            mb = full.matrix.nbytes / 1e6
            print(
                f"| {n:,} | {load:.1f} s | {f32:.0f} ms | {f16:.0f} ms | {tenth:.0f} ms | {tenth16:.0f} ms | {kw:.0f} ms | {mb:,.0f} MB |"
            )
            store.close()
    return 0


if __name__ == "__main__":
    try:
        sizes = [int(a.replace(",", "").replace("_", "")) for a in sys.argv[1:]] or [100000]
    except ValueError:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sqlite3.enable_callback_tracebacks(True)
    sys.exit(main(sizes))
