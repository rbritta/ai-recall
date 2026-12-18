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
- recall@k: share of the targets found in the first k: each `relevant` ref is one, and `contains` is one
  (its phrases are ways of saying the same thing).

Tags break the numbers down, so it shows where words win (exact codes, names) and where meaning wins
(paraphrases), and whether fusing them loses anything. A small set moves a lot with one question, so the
report gives each MRR a 95% bootstrap interval, and compares one mode (hybrid as configured, in a sweep)
with each other one question by question: wins and losses at hit@3 with the exact McNemar p-value
(Holm-adjusted when there are several comparisons), and the paired difference in MRR with its interval.
With a baseline (the `--json` of an earlier run), it lists the questions each mode lost and gained.

A search that comes back with a warning (the embedder down, a live source failing) measured something
else than asked: the report lists those questions, and gates fail while there are any. A `relevant` ref
that is not in the index can never be found: the report says so too. Refs by line move when a document is
edited; for documents that change, `contains` is the sturdier target.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import as_list
from .embedders import EmbedderError
from .search import MODES, fold, parse_ref

CUTS = (1, 3, 10)
GATE = "METRIC=VALUE, e.g. hit@3=0.8 or keyword.mrr=0.5"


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
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{n}: not JSON ({e.msg})") from None
        if not isinstance(d, dict) or not isinstance(d.get("q"), str) or not d["q"].strip():
            raise ValueError(f"{path}:{n}: each line is an object with the question in `q`")
        q = Question(
            id=str(d.get("id") or f"q{n}"),
            q=d["q"],
            relevant=as_list(d.get("relevant")),
            contains=as_list(d.get("contains")),
            tags=as_list(d.get("tags")),
            sources=as_list(d.get("sources")) or None,
        )
        if not q.relevant and not q.contains:
            raise ValueError(f"{path}:{n}: question {q.id!r} has neither `relevant` nor `contains`")
        if q.id in ids:
            raise ValueError(f"{path}:{n}: question id {q.id!r} is repeated")
        ids.add(q.id)
        out.append(q)
    return out


def targets_hit(hit, q: Question) -> set[str]:
    """Which of the question's targets this hit satisfies, with the hits folded into it: their text is on
    the page, in this one."""
    found = set()
    for other in getattr(hit, "folded", ()):
        found |= targets_hit(other, q)
    for r in q.relevant:
        src, key, frag = parse_ref(r)
        if hit.source != src or hit.key != key:
            continue
        if frag is None:
            found.add(r)
        elif frag[0] == "lines":
            if hit.start_line and hit.start_line <= frag[2] and (hit.end_line or hit.start_line) >= frag[1]:
                found.add(r)
        elif frag[0] == "chunk" and hit.ord == frag[1]:
            found.add(r)
    text = fold(hit.text)
    for c in q.contains:
        if fold(c) in text:
            found.add("contains:" + c)
    return found


def missing_targets(recall, questions: list[Question]) -> list[str]:
    """The `relevant` refs that name nothing in the index (a typo, a renamed file, a source not synced):
    a question with one can never be answered, and would count as a miss."""
    out = []
    for q in questions:
        for r in q.relevant:
            try:
                src, key, _ = parse_ref(r)
            except ValueError as e:
                out.append(f"{q.id}: {r}: {e}")
                continue
            source = recall.sources.get(src)
            if source is None:
                out.append(f"{q.id}: {r}: no source {src!r} in the configuration")
            elif not source.live and recall.store.doc(src, key) is None:
                out.append(f"{q.id}: {r}: not in the index")
    return out


@dataclass
class ModeResult:
    mode: str
    # id -> {"rank": int | None, "recall": float, "ms": float, "refs": [...], "warnings": [...]}
    per_question: dict = field(default_factory=dict)

    @property
    def degraded(self) -> dict[str, list[str]]:
        """Questions whose search came back with warnings: what they measured is not what was asked."""
        return {qid: v["warnings"] for qid, v in self.per_question.items() if v.get("warnings")}

    def metrics(self, ids=None, k: int = 10) -> dict:
        rows = [v for qid, v in self.per_question.items() if ids is None or qid in ids]
        n = len(rows) or 1
        m = {f"hit@{c}": sum(1 for r in rows if r["rank"] and r["rank"] <= c) / n for c in CUTS if c <= k}
        m["mrr"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
        m[f"recall@{k}"] = sum(r["recall"] for r in rows) / n
        m["ms"] = sum(r["ms"] for r in rows) / n
        return m


def configured(entries: list[tuple[str, str, dict]], recall) -> str | None:
    """The label of the hybrid entry measured at the settings `recall` has, if one was measured."""
    for label, mode, settings in entries:
        if mode == "hybrid" and all(getattr(recall, name) == value for name, value in settings.items()):
            return label
    return None


def variants(modes, fusions=None, alphas=None, rrf_ks=None) -> list[tuple[str, str, dict]]:
    """(label, mode, settings) to measure: hybrid once per fusion and alpha asked for, and rank fusion once
    per k (its constant moves its results as much as alpha does)."""
    if rrf_ks and not fusions:
        fusions = ["rrf"]
    out = []
    for m in modes:
        if m != "hybrid" or (not fusions and not alphas):
            out.append((m, m, {}))
            continue
        for f in fusions or [None]:
            for a in alphas or [None]:
                for rk in (rrf_ks or [None]) if f == "rrf" else [None]:
                    settings = {k: v for k, v in (("fusion", f), ("alpha", a), ("rrf_k", rk)) if v is not None}
                    label = "hybrid" + (
                        ""
                        if not settings
                        else " (" + ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}" for k, v in settings.items()) + ")"
                    )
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
            try:
                hits, warnings = recall.search(q.q, k=k, mode=mode, sources=q.sources)
            except (EmbedderError, ValueError) as e:  # one question that cannot be searched is a degraded row, not the end
                hits, warnings = [], [f"the search failed: {e}"]
            ms = (time.perf_counter() - t0) * 1000
            rank, got = None, set()
            for i, h in enumerate(hits, 1):
                t = targets_hit(h, q)
                if t and rank is None:
                    rank = i
                got |= t
            found = len([t for t in got if not t.startswith("contains:")]) + any(t.startswith("contains:") for t in got)
            res.per_question[q.id] = {
                "rank": rank,
                "recall": found / (len(q.relevant) + bool(q.contains)),
                "ms": ms,
                "refs": [h.ref for h in hits],
                "warnings": list(warnings),
            }
        for name, value in saved.items():
            setattr(recall, name, value)
        results[label] = res
    return results


def bootstrap_mrr(res: ModeResult, rounds: int = 2000, seed: int = 7) -> tuple[float, float]:
    """A 95% interval for the MRR, by resampling the questions."""
    rr = [1 / v["rank"] if v["rank"] else 0.0 for v in res.per_question.values()]
    if not rr:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(rr, k=len(rr))) / len(rr) for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]


def paired_mrr(a: ModeResult, b: ModeResult, rounds: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """The difference in MRR between a and b on the same questions, with a 95% interval from resampling
    the questions (paired: each round takes both answers to a question)."""
    ids = [qid for qid in a.per_question if qid in b.per_question]
    if not ids:
        return 0.0, 0.0, 0.0

    def rr(v):
        return 1 / v["rank"] if v["rank"] else 0.0

    d = [rr(a.per_question[i]) - rr(b.per_question[i]) for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(rounds))
    return sum(d) / len(d), means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]


def holm(ps: list[float]) -> list[float]:
    """Holm's adjustment: with m comparisons, a p-value has to be small for each of them at once."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.2g}"


def paired(a: ModeResult, b: ModeResult, cut: int = 3) -> tuple[int, int, float]:
    """Questions a finds in the first `cut` and b does not, the reverse, and the exact two-sided McNemar
    p-value: how likely a split at least this uneven is when the two are equally good."""

    def hit(v):
        return bool(v["rank"] and v["rank"] <= cut)

    wins = sum(1 for qid, v in a.per_question.items() if hit(v) and not hit(b.per_question.get(qid, {"rank": None})))
    losses = sum(1 for qid, v in a.per_question.items() if not hit(v) and hit(b.per_question.get(qid, {"rank": None})))
    n = wins + losses
    if n == 0:
        return 0, 0, 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return wins, losses, min(1.0, 2 * tail)


def report_markdown(
    results: dict[str, ModeResult], questions: list[Question], k: int = 10, missing: list[str] | None = None, reference: str | None = None
) -> str:
    """The eval as markdown. `reference` is the mode the others are compared with, question by question
    (default: the last one); in a sweep, give the one at the configured settings."""
    modes = list(results)
    first = results[modes[0]].metrics(k=k)
    cols = [c for c in first if c != "ms"] + ["ms"]
    out = [
        f"{len(questions)} questions, first {k} hits.",
        "",
        "| mode | " + " | ".join(cols) + " | mrr 95% |",
        "|---" * (len(cols) + 2) + "|",
    ]
    for m in modes:
        met = results[m].metrics(k=k)
        lo, hi = bootstrap_mrr(results[m])
        cells = " | ".join(f"{met[c]:.0f}" if c == "ms" else f"{met[c]:.2f}" for c in cols)
        out.append(f"| {m} | {cells} | {lo:.2f}-{hi:.2f} |")
    last = reference if reference in results else modes[-1]
    cut = 3 if k >= 3 else 1
    others = [m for m in modes if m != last]
    if others:
        tests = [paired(results[last], results[m], cut) for m in others]
        adjusted = holm([p for _, _, p in tests])
        many = len(others) > 1
        out += ["", f"{last} against each, question by question (hit@{cut}; MRR difference with its 95% interval):", ""]
        for m, (wins, losses, p), adj in zip(others, tests, adjusted):
            d, lo, hi = paired_mrr(results[last], results[m])
            holm_note = f", {fmt_p(adj)} after Holm" if many else ""
            out.append(
                f"- {m}: {last} finds {wins} it misses, misses {losses} it finds (McNemar p = {fmt_p(p)}{holm_note}); "
                f"MRR {d:+.2f} ({lo:+.2f} to {hi:+.2f})"
            )
    tags = sorted({t for q in questions for t in q.tags})
    if tags:
        cut = "hit@3" if "hit@3" in first else next(iter(first))
        shown = modes
        if len(modes) > 6:
            # a sweep: the single lists, the configured setting and the best one, not twenty columns
            best = max(modes, key=lambda m: results[m].metrics(k=k)["mrr"])
            shown = [m for m in modes if " (" not in m or m in (last, best)]
        out += ["", f"{cut} by tag:", "", "| tag | n | " + " | ".join(shown) + " |", "|---" * (len(shown) + 2) + "|"]
        for t in tags:
            ids = {q.id for q in questions if t in q.tags}
            out.append(f"| {t} | {len(ids)} | " + " | ".join(f"{results[m].metrics(ids, k)[cut]:.2f}" for m in shown) + " |")
    misses = [q for q in questions if results[last].per_question[q.id]["rank"] is None]
    if misses:
        out += ["", f"Not found by {last} in the first {k}:"]
        out += [f"- {q.id}: {q.q}" for q in misses]
    for m in modes:
        degraded = results[m].degraded
        if degraded:
            out += ["", f"{m}: {len(degraded)} search(es) came back with warnings, so they measured something else:"]
            out += [f"- {qid}: {'; '.join(w)}" for qid, w in degraded.items()]
    if missing:
        out += ["", "Targets that are not in the index (those questions can never be found):"]
        out += [f"- {line}" for line in missing]
    return "\n".join(out)


def parse_gate(g: str) -> tuple[str, float]:
    name, eq, value = g.partition("=")
    try:
        number = float(value)
    except ValueError:
        number = None
    if not eq or not name.strip() or number is None:
        raise ValueError(f"--gate {g!r}: write {GATE}")
    return name.strip(), number


def from_json(data: dict) -> dict[str, ModeResult]:
    """The results of an earlier run, from its `--json`."""
    out = {}
    for label, m in (data.get("modes") or {}).items():
        res = ModeResult(label)
        res.per_question = {qid: {"recall": 0.0, "ms": 0.0, **v} for qid, v in (m.get("questions") or {}).items()}
        out[label] = res
    return out


def against_baseline(results: dict[str, ModeResult], baseline: dict[str, ModeResult], cut: int = 3) -> dict[str, dict]:
    """Per mode in both runs: the questions found in the first `cut` before and not now (lost), the reverse
    (gained), the McNemar p-value and the MRR difference."""
    out = {}
    for m in results:
        if m not in baseline:
            continue
        now, before = results[m].per_question, baseline[m].per_question

        def hit(v):
            return bool(v and v.get("rank") and v["rank"] <= cut)

        lost = [q for q in now if hit(before.get(q)) and not hit(now[q])]
        gained = [q for q in now if hit(now[q]) and not hit(before.get(q))]
        _, _, p = paired(results[m], baseline[m], cut)
        d, lo, hi = paired_mrr(results[m], baseline[m])
        out[m] = {"lost": lost, "gained": gained, "p": p, "mrr": (d, lo, hi)}
    return out


def baseline_markdown(diff: dict[str, dict], cut: int = 3) -> str:
    out = ["", f"Against the baseline, question by question (hit@{cut}):", ""]
    for m, d in diff.items():
        mrr, lo, hi = d["mrr"]
        out.append(
            f"- {m}: lost {len(d['lost'])}, gained {len(d['gained'])} (McNemar p = {fmt_p(d['p'])}); MRR {mrr:+.2f} ({lo:+.2f} to {hi:+.2f})"
        )
        if d["lost"]:
            out.append(f"  lost: {', '.join(d['lost'])}")
    return "\n".join(out)


def check_gates(results: dict[str, ModeResult], gates: list[str], k: int = 10, default: str | None = None) -> list[str]:
    """Gates like "hit@3=0.8" (on `default`: hybrid as configured; else hybrid, or the last mode) or
    "keyword.mrr=0.5". Returns failures. A gate on a mode whose searches came back with warnings fails: it
    did not measure what it says."""
    failures = []
    default_mode = default if default in results else "hybrid" if "hybrid" in results else list(results)[-1]
    known = sorted(results, key=len, reverse=True)
    for g in gates:
        name, value = parse_gate(g)
        mode = next((m for m in known if name.startswith(m + ".")), None)
        if mode is None and name.split(".")[0] in MODES and "." in name:
            mode = name.split(".")[0]
        metric = name[len(mode) + 1 :] if mode else name
        mode = mode or default_mode
        if mode not in results:
            failures.append(f"{g}: mode {mode!r} was not run")
            continue
        met = results[mode].metrics(k=k)
        if results[mode].degraded:
            failures.append(f"{g}: {len(results[mode].degraded)} {mode} search(es) came back with warnings")
            continue
        if metric not in met:
            failures.append(f"{g}: no metric {metric!r}; one of {', '.join(met)}")
            continue
        if met[metric] < value:
            failures.append(f"{mode}.{metric} = {met[metric]:.3f}, below {value:g}")
    return failures
