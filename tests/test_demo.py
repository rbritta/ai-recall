"""The README's demo table is what replaying the demo gives: run it from the recorded vectors and compare."""

import shutil
from pathlib import Path

from ai_recall import Recall, load_config
from ai_recall.evaluate import load_questions, run_eval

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


def demo_table(tmp_path) -> str:
    copy = tmp_path / "handbook"
    shutil.copytree(DEMO, copy, ignore=shutil.ignore_patterns(".recall"))
    r = Recall(load_config(copy / "recall.toml"), log=lambda m: None)
    try:
        rep = r.sync()
        assert not rep.errors and rep.missing_vectors == 0, "every passage has a recorded vector"
        res = run_eval(r, load_questions(copy / "questions.jsonl"), modes=ROWS)
    finally:
        r.close()
    lines = ["| | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for label, _, _ in ROWS:
        m = res[label].metrics()
        lines.append(f"| {label} | " + " | ".join(f"{m[c]:.2f}" for c in COLUMNS) + " |")
    return "\n".join(lines)


def test_the_readme_shows_the_demo_numbers(tmp_path):
    table = demo_table(tmp_path)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert table in readme, "README.md is out of date; its demo table should be:\n" + table
