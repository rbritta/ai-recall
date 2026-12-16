"""How well a fusion tuned on some questions does on others: nested cross-validation of the fusion settings.

    python scripts/fusion_cv.py path/to/recall.toml questions.jsonl [--folds 5] [--repeats 20]

A sweep (`ai-recall eval --fusion ... --alpha ...`) shows each setting's numbers on the same questions it
would be chosen on, so its best row flatters the winner. Here, for each fusion, the weight (and for rank
fusion its constant) is chosen on all folds but one and measured on the one left out; repeated over
shuffled splits, the held-out MRR says what tuning on a set this size is worth on questions it has not seen.
The fixed default and the single lists are measured on every question, with nothing to tune.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from ai_recall import Recall, load_config
from ai_recall.evaluate import load_questions, run_eval, variants

ALPHAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
RRF_KS = [1, 2, 5, 10, 20, 60]


def rr(v: dict) -> float:
    return 1 / v["rank"] if v["rank"] else 0.0


def hit3(v: dict) -> float:
    return 1.0 if v["rank"] and v["rank"] <= 3 else 0.0


def measure(config: Path, questions_file: Path) -> tuple[dict, list, str]:
    """Every question's rank under each setting: the single lists, the configured hybrid and the grid."""
    questions = load_questions(questions_file)
    r = Recall(load_config(config), log=lambda m: None)
    try:
        grid = variants(["hybrid"], ["zscore", "convex"], ALPHAS) + variants(["hybrid"], ["rrf"], ALPHAS, RRF_KS)
        settings = f"{r.fusion}, alpha {r.alpha:g}" + (f", rrf_k {r.rrf_k:g}" if r.fusion == "rrf" else "")
        results = run_eval(
            r, questions, modes=[("keyword", "keyword", {}), ("semantic", "semantic", {}), ("configured", "hybrid", {}), *grid]
        )
    finally:
        r.close()
    degraded = {m: len(res.degraded) for m, res in results.items() if res.degraded}
    if degraded:
        raise RuntimeError(f"searches came back with warnings, so this measured something else: {degraded}")
    return {label: res.per_question for label, res in results.items()}, grid, settings


def cross_validate(per: dict, grid: list, folds: int = 5, repeats: int = 20, seed: int = 7) -> dict:
    """Per fusion: its best setting on all questions with its MRR and hit@3 there, the held-out MRR and
    hit@3 when the setting is chosen on the other folds, and how often each setting was chosen."""
    ids = list(per["keyword"])
    families = {f: [label for label, _, s in grid if s.get("fusion") == f] for f in ("zscore", "convex", "rrf")}
    rng = random.Random(seed)
    out = {f: {"held_mrr": 0.0, "held_hit3": 0.0, "chosen": {}} for f in families}
    for _ in range(repeats):
        order = ids[:]
        rng.shuffle(order)
        for fold in (order[i::folds] for i in range(folds)):
            left_out = set(fold)
            train = [q for q in ids if q not in left_out]
            for f, labels in families.items():
                best = max(labels, key=lambda label: sum(rr(per[label][q]) for q in train))
                out[f]["chosen"][best] = out[f]["chosen"].get(best, 0) + 1
                out[f]["held_mrr"] += sum(rr(per[best][q]) for q in fold)
                out[f]["held_hit3"] += sum(hit3(per[best][q]) for q in fold)
    for f, labels in families.items():
        out[f]["held_mrr"] /= len(ids) * repeats
        out[f]["held_hit3"] /= len(ids) * repeats
        best = max(labels, key=lambda label: mean(per, label, rr))
        out[f].update(best=best, mrr=mean(per, best, rr), hit3=mean(per, best, hit3))
    return out


def mean(per: dict, label: str, fn) -> float:
    return sum(fn(v) for v in per[label].values()) / len(per[label])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config")
    p.add_argument("questions")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    try:
        per, grid, settings = measure(Path(args.config), Path(args.questions))
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    cv = cross_validate(per, grid, args.folds, args.repeats, args.seed)

    def cell(label):
        return f"{mean(per, label, rr):.2f} ({mean(per, label, hit3):.2f})"

    print(f"{len(per['keyword'])} questions, {args.folds} folds, {args.repeats} shuffles. MRR (hit@3):\n")
    print("| | measured on every question | tuned on the other folds, measured on the held-out one |")
    print("|---|---|---|")
    for label in ("keyword", "semantic"):
        print(f"| {label} | {cell(label)} | nothing to tune |")
    print(f"| hybrid as configured ({settings}) | {cell('configured')} | nothing to tune |")
    for f, c in cv.items():
        print(
            f"| {f}, best on all of them: {c['best'][len('hybrid (') : -1]} | {c['mrr']:.2f} ({c['hit3']:.2f}) | {c['held_mrr']:.2f} ({c['held_hit3']:.2f}) |"
        )
    print("\nSettings chosen on the training folds, and how often:")
    for f, c in cv.items():
        top = sorted(c["chosen"].items(), key=lambda kv: -kv[1])[:4]
        print(f"- {f}: " + "; ".join(f"{label[len('hybrid (') : -1]} x{n}" for label, n in top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
