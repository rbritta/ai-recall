"""The README's demo tables and the numbers in its prose are what replaying the demo gives: run it from the
recorded vectors and compare."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from ai_recall import Recall, load_config
from ai_recall.evaluate import fmt_p, load_questions, paired, paired_mrr, run_eval, variants

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "examples" / "handbook"

ROWS = [
    ("words only", "keyword", {}),
    ("meaning only", "semantic", {}),
    ("hybrid, rank fusion (RRF)", "hybrid", {"fusion": "rrf"}),
    ("hybrid, min-max fusion", "hybrid", {"fusion": "convex"}),
    ("hybrid, z-score fusion (default)", "hybrid", {}),
]
COLUMNS = ("hit@1", "hit@3", "hit@10", "mrr")
ALPHAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
FUSIONS = [("z-score", "zscore"), ("min-max", "convex"), ("rank fusion", "rrf")]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    copy = tmp_path_factory.mktemp("demo") / "handbook"
    shutil.copytree(DEMO, copy, ignore=shutil.ignore_patterns(".recall"))
    r = Recall(load_config(copy / "recall.toml"), log=lambda m: None)
    try:
        rep = r.sync()
        assert not rep.errors and rep.missing_vectors == 0, "every passage has a recorded vector"
        questions = load_questions(copy / "questions.jsonl")
        grid = variants(["hybrid"], [f for _, f in FUSIONS], ALPHAS) + variants(["hybrid"], ["rrf"], [0.7], [2])
        res = run_eval(r, questions, modes=ROWS + grid)
        lr = next(q for q in questions if q.id == "lr-5007")
        by_mode = {m: [h.text for h in r.search(lr.q, k=10, mode=m)[0]] for m in ("keyword", "semantic")}
    finally:
        r.close()
    assert not any(v.degraded for v in res.values()), "the replay measured what it says"
    return {"copy": copy, "questions": questions, "res": res, "lr5007": (lr, by_mode)}


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def mrr(res, label):
    return res[label].metrics()["mrr"]


def test_the_readme_shows_the_demo_numbers(demo, readme):
    res = demo["res"]
    lines = ["| | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for label, _, _ in ROWS:
        m = res[label].metrics()
        lines.append(f"| {label} | " + " | ".join(f"{m[c]:.2f}" for c in COLUMNS) + " |")
    table = "\n".join(lines)
    assert table in readme, "README.md is out of date; its demo table should be:\n" + table


def test_the_readme_shows_the_weights_table(demo, readme):
    res = demo["res"]
    lines = ["| alpha | " + " | ".join(f"{a:g}" for a in ALPHAS) + " |", "|---" * (len(ALPHAS) + 1) + "|"]
    for name, f in FUSIONS:
        lines.append(f"| {name} | " + " | ".join(f"{mrr(res, f'hybrid (fusion {f}, alpha {a:g})'):.2f}" for a in ALPHAS) + " |")
    table = "\n".join(lines)
    assert table in readme, "README.md is out of date; its table across weights should be:\n" + table


def test_the_numbers_in_the_readme_prose(demo, readme):
    res, questions = demo["res"], demo["questions"]
    hybrid, words, meaning = res["hybrid, z-score fusion (default)"], res["words only"], res["meaning only"]
    para = {q.id for q in questions if "paraphrase" in q.tags}
    claims = [f"{words.metrics(para)['hit@3']:.2f} at hit@3 on the {len(para)} paraphrases"]
    claims.append(
        f"keyword search alone finds {words.metrics(para)['hit@3']:.0%} of the paraphrased questions in its first three hits, and hybrid finds all of them"
    )
    assert hybrid.metrics(para)["hit@3"] == 1.0
    wins, losses, p = paired(hybrid, words, 3)
    assert losses == 0, "the README says hybrid misses none that words find"
    claims.append(f"Hybrid finds {wins} questions in its first three that words alone miss, and misses none they find (p = {fmt_p(p)})")
    wins, losses, _ = paired(hybrid, meaning, 3)
    d, lo, hi = paired_mrr(hybrid, meaning)
    assert (wins, losses) == (1, 0), "the README says hybrid is ahead of meaning by one question at hit@3"
    claims.append(f"by {d:.2f} in MRR (interval {lo:+.2f} to {hi:+.2f})")
    rrf60 = res["hybrid (fusion rrf, alpha 0.6)"]
    wins, losses, _ = paired(hybrid, rrf60, 3)
    d, lo, hi = paired_mrr(hybrid, rrf60)
    assert losses == 0
    claims.append(
        f"z-score fusion finds {wins} questions in its first three that rank fusion with k = 60 misses, and none the other way, and is {d:.2f} ahead in MRR ({lo:.2f} to {hi:.2f})"
    )
    claims.append(f"k = 2 at 0.7 reaches {mrr(res, 'hybrid (fusion rrf, alpha 0.7, rrf_k 2)'):.2f}")
    best = max(mrr(res, label) for label in res if label.startswith("hybrid ("))
    claims.append(f"({mrr(res, 'hybrid, z-score fusion (default)'):.2f} against {best:.2f} here")
    claims.append(f"rank fusion at its usual constant is {best - mrr(res, 'hybrid (fusion rrf, alpha 0.6)'):.2f} behind on the demo")
    for c in claims:
        assert c in readme, "README.md is out of date; it should say: " + c


def test_meaning_alone_misses_lr_5007_as_the_readme_says(demo):
    lr, by_mode = demo["lr5007"]
    target = lr.contains[0]
    assert target in by_mode["keyword"][0], "words put it first"
    assert not any(target in t for t in by_mode["semantic"]), "meaning leaves it out of the first ten"


def test_the_cross_validated_fusions_in_the_readme(demo, readme):
    spec = importlib.util.spec_from_file_location("fusion_cv", ROOT / "scripts" / "fusion_cv.py")
    cv_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv_mod)
    per, grid, _ = cv_mod.measure(demo["copy"] / "recall.toml", demo["copy"] / "questions.jsonl")
    cv = cv_mod.cross_validate(per, grid)
    zscore, convex, rrf = (f"{cv[f]['held_mrr']:.2f}" for f in ("zscore", "convex", "rrf"))
    claim = f"z-score and min-max reach {zscore} and {convex} on the demo and rank fusion {rrf}"
    assert claim in readme, "README.md is out of date; it should say: " + claim


def test_the_search_at_the_top_of_the_readme_is_what_it_prints(demo, readme, capsys):
    import re

    from ai_recall.cli import main

    command = '$ ai-recall search "the robot keeps halting because it gets too hot" -k 3\n'
    shown = readme.split(command, 1)[1].split("```", 1)[0]
    capsys.readouterr()
    assert (
        main(["--config", str(demo["copy"] / "recall.toml"), "search", "the robot keeps halting because it gets too hot", "-k", "3"]) == 0
    )
    printed = capsys.readouterr().out

    def undated(text):  # a file's date is when it was checked out
        return re.sub(r"  \d{4}-\d{2}-\d{2}$", "  DATE", text, flags=re.M)

    assert undated(printed) == undated(shown), "README.md is out of date; the search prints:\n" + printed
