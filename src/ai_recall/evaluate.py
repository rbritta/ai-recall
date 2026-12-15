"""Retrieval evals: does the right passage come back, and how high?

A questions file is JSON Lines, one question per line:

    {"id": "rotate-keys", "q": "how often do we change the API keys", "relevant": ["docs:security.md#L40-L52"], "tags": ["paraphrase"]}
    {"id": "err-4012", "q": "E4012", "relevant": ["docs:errors.md"], "tags": ["exact"]}
    {"id": "vendor", "q": "who supplies the badges", "contains": ["Acme Badges"]}

A hit is relevant when it falls in a `relevant` ref (a whole document, or overlapping its lines), or
when its text contains one of `contains` (case and accents ignored). Each mode is measured on the same
questions:

- hit@n: share of questions with a relevant hit in the first n.
- MRR: the mean of 1 / rank of the first relevant hit (0 when none in the first k).
- recall@k: share of the expected refs and texts found in the first k.

Tags break the numbers down, so it shows where words win (exact codes, names) and where meaning wins
(paraphrases), and whether fusing them loses anything.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .search import fold, parse_ref

CUTS = (1, 3, 10)


@dataclass
class Question:
    id: str
    q: str
    relevant: list[str] = field(default_factory=list)
    contains: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    sources: list[str] | None = None


def load_questions(path: str | Path) -> list[Question]:
    out, ids = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        d = json.loads(line)
        q = Question(
            id=str(d.get("id") or f"q{n}"),
            q=d["q"],
            relevant=list(d.get("relevant") or []),
            contains=[d["contains"]] if isinstance(d.get("contains"), str) else list(d.get("contains") or []),
            tags=list(d.get("tags") or []),
            sources=d.get("sources"),
        )
        if not q.relevant and not q.contains:
            raise ValueError(f"{path}:{n}: question {q.id!r} has neither `relevant` nor `contains`")
        if q.id in ids:
            raise ValueError(f"{path}:{n}: question id {q.id!r} is repeated")
        ids.add(q.id)
        out.append(q)
    return out


def _lines(ref: str):
    _, _, frag = parse_ref(ref)
    return (frag[1], frag[2]) if frag and frag[0] == "lines" else None


def targets_hit(hit, q: Question) -> set[str]:
    """Which of the question's targets this hit satisfies."""
    found = set()
    for r in q.relevant:
        src, key, frag = parse_ref(r)
        if hit.source != src or hit.key != key:
            continue
        if frag is None:
            found.add(r)
        elif frag[0] == "lines":
            got = _lines(hit.ref)
            if got and got[0] <= frag[2] and got[1] >= frag[1]:
                found.add(r)
        elif frag[0] == "chunk" and hit.ref.endswith(f"#c{frag[1]}"):
            found.add(r)
    text = fold(hit.text)
    for c in q.contains:
        if fold(c) in text:
            found.add("contains:" + c)
    return found


@dataclass
class ModeResult:
    mode: str
    per_question: dict = field(default_factory=dict)  # id -> {"rank": int | None, "recall": float, "ms": float}

    def metrics(self, ids=None, k: int = 10) -> dict:
        rows = [v for qid, v in self.per_question.items() if ids is None or qid in ids]
        n = len(rows) or 1
        m = {f"hit@{c}": sum(1 for r in rows if r["rank"] and r["rank"] <= c) / n for c in CUTS if c <= k}
        m["mrr"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
        m[f"recall@{k}"] = sum(r["recall"] for r in rows) / n
        m["ms"] = sum(r["ms"] for r in rows) / n
        return m


def variants(modes, fusions=None, alphas=None) -> list[tuple[str, str, dict]]:
    """(label, mode, settings) to measure: hybrid once per fusion and alpha asked for."""
    out = []
    for m in modes:
        if m != "hybrid" or (not fusions and not alphas):
            out.append((m, m, {}))
            continue
        for f in fusions or [None]:
            for a in (alphas if f != "rrf" else None) or [None]:
                settings = {k: v for k, v in (("fusion", f), ("alpha", a)) if v is not None}
                label = "hybrid" + ("" if not settings else " (" + ", ".join(f"{k} {v}" for k, v in settings.items()) + ")")
                out.append((label, m, settings))
    return out


def run_eval(recall, questions: list[Question], modes=("keyword", "semantic", "hybrid"), k: int = 10) -> dict[str, ModeResult]:
    results = {}
    for entry in modes:
        label, mode, settings = entry if isinstance(entry, tuple) else (entry, entry, {})
        saved = {name: getattr(recall, name) for name in settings}
        for name, value in settings.items():
            setattr(recall, name, value)
        res = ModeResult(label)
        for q in questions:
            t0 = time.perf_counter()
            hits, _ = recall.search(q.q, k=k, mode=mode, sources=q.sources)
            ms = (time.perf_counter() - t0) * 1000
            rank, got = None, set()
            for i, h in enumerate(hits, 1):
                t = targets_hit(h, q)
                if t and rank is None:
                    rank = i
                got |= t
            total = len(q.relevant) + len(q.contains)
            res.per_question[q.id] = {"rank": rank, "recall": len(got) / total, "ms": ms}
        for name, value in saved.items():
            setattr(recall, name, value)
        results[label] = res
    return results


def report_markdown(results: dict[str, ModeResult], questions: list[Question], k: int = 10) -> str:
    modes = list(results)
    first = results[modes[0]].metrics(k=k)
    cols = [c for c in first if c != "ms"] + ["ms"]
    out = [f"{len(questions)} questions, first {k} hits.", "", "| mode | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m in modes:
        met = results[m].metrics(k=k)
        out.append(f"| {m} | " + " | ".join(f"{met[c]:.0f}" if c == "ms" else f"{met[c]:.2f}" for c in cols) + " |")
    tags = sorted({t for q in questions for t in q.tags})
    if tags:
        cut = "hit@3" if "hit@3" in first else next(iter(first))
        out += ["", f"{cut} by tag:", "", "| tag | n | " + " | ".join(modes) + " |", "|---" * (len(modes) + 2) + "|"]
        for t in tags:
            ids = {q.id for q in questions if t in q.tags}
            out.append(f"| {t} | {len(ids)} | " + " | ".join(f"{results[m].metrics(ids, k)[cut]:.2f}" for m in modes) + " |")
    last = modes[-1]
    misses = [q for q in questions if results[last].per_question[q.id]["rank"] is None]
    if misses:
        out += ["", f"Not found by {last} in the first {k}:"]
        out += [f"- {q.id}: {q.q}" for q in misses]
    return "\n".join(out)


def check_gates(results: dict[str, ModeResult], gates: list[str], k: int = 10) -> list[str]:
    """Gates like "hit@3=0.8" (on hybrid, or the last mode) or "keyword.mrr=0.5". Returns failures."""
    failures = []
    default_mode = "hybrid" if "hybrid" in results else list(results)[-1]
    known = sorted(results, key=len, reverse=True)
    for g in gates:
        name, _, value = g.partition("=")
        mode = next((m for m in known if name.startswith(m + ".")), None)
        metric = name[len(mode) + 1 :] if mode else name
        mode = mode or default_mode
        if mode not in results:
            failures.append(f"{g}: mode {mode!r} was not run")
            continue
        met = results[mode].metrics(k=k)
        if metric not in met:
            failures.append(f"{g}: no metric {metric!r}; one of {', '.join(met)}")
            continue
        if met[metric] < float(value):
            failures.append(f"{mode}.{metric} = {met[metric]:.3f}, below {value}")
    return failures
