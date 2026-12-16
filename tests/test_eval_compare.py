"""Comparing runs: the numbers the eval prints to say one setting is better than another."""

import json

from ai_recall.cli import main
from ai_recall.embedders import EmbedderError
from ai_recall.evaluate import ModeResult, Question, check_gates, fmt_p, holm, paired_mrr, run_eval, variants

from .conftest import write


def result(label, ranks):
    res = ModeResult(label)
    res.per_question = {qid: {"rank": r, "recall": 1.0 if r else 0.0, "ms": 1.0, "refs": [], "warnings": []} for qid, r in ranks.items()}
    return res


def test_holm_and_the_p_value_format():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert holm([0.5]) == [0.5] and holm([]) == []
    assert holm([0.4, 0.5]) == [0.8, 0.8], "never below an earlier one, never above 1"
    assert fmt_p(0.0004) == "< 0.001" and fmt_p(0.0412) == "0.041" and fmt_p(1.0) == "1"


def test_paired_mrr_difference_and_its_interval():
    a = result("a", {"q1": 1, "q2": 1, "q3": None})
    b = result("b", {"q1": 2, "q2": 1, "q3": None})
    d, lo, hi = paired_mrr(a, b)
    assert abs(d - 0.5 / 3) < 1e-9 and lo <= d <= hi
    assert paired_mrr(a, a) == (0.0, 0.0, 0.0)


def test_alternatives_in_contains_are_one_target(recall):
    qs = [Question("pet", "dog doctor", contains=["veterinarian", "nothing says this"])]
    res = run_eval(recall, qs, modes=["hybrid"], k=10)
    assert res["hybrid"].per_question["pet"]["recall"] == 1.0, "one of the ways to say it was found"
    qs = [Question("both", "E4012", relevant=["docs:security.md#L8-L10"], contains=["no such words anywhere"])]
    res = run_eval(recall, qs, modes=["keyword"], k=10)
    assert res["keyword"].per_question["both"]["recall"] == 0.5, "a ref and a phrase are two targets"


def test_one_question_that_cannot_be_searched_does_not_end_the_run(recall, monkeypatch):
    real = recall.search

    def search(q, **kw):
        if q == "boom":
            raise EmbedderError("the embedder refused this text", per_input=True)
        return real(q, **kw)

    monkeypatch.setattr(recall, "search", search)
    qs = [Question("boom", "boom", contains=["x"]), Question("ok", "E4012", relevant=["docs:security.md#L8-L10"])]
    res = run_eval(recall, qs, modes=["keyword"], k=10)
    assert res["keyword"].per_question["ok"]["rank"] == 1
    assert "the search failed" in res["keyword"].per_question["boom"]["warnings"][0]
    assert check_gates(res, ["hit@1=0.1"]), "a question that was not searched fails the gate"


def test_gates_default_to_the_configured_setting_in_a_sweep():
    res = {
        "keyword": result("keyword", {"q": None}),
        "hybrid (alpha 0.6)": result("x", {"q": 1}),
        "hybrid (alpha 0.9)": result("y", {"q": None}),
    }
    assert check_gates(res, ["hit@1=1"]), "without a reference, the last row"
    assert check_gates(res, ["hit@1=1"], default="hybrid (alpha 0.6)") == []


def test_rank_fusion_is_swept_by_its_constant():
    got = [label for label, _, _ in variants(["keyword", "hybrid"], rrf_ks=[2, 60])]
    assert got == ["keyword", "hybrid (fusion rrf, rrf_k 2)", "hybrid (fusion rrf, rrf_k 60)"]
    got = variants(["hybrid"], fusions=["zscore", "rrf"], alphas=[0.6], rrf_ks=[2])
    assert [s for _, _, s in got] == [{"fusion": "zscore", "alpha": 0.6}, {"fusion": "rrf", "alpha": 0.6, "rrf_k": 2}]


def make_project(tmp_path):
    write(
        tmp_path,
        {"notes/a.md": "# Alpha\n\nThe alpha release ships on Friday.\n", "notes/b.md": "# Beta\n\nThe beta build is on Monday.\n"},
    )
    assert main(["init", "--dir", str(tmp_path)]) == 0
    cfg = tmp_path / "recall.toml"
    cfg.write_text(cfg.read_text().replace('path = "."', 'path = "notes"'))
    assert main(["--config", str(cfg), "sync"]) == 0
    return str(cfg)


def test_a_run_against_a_baseline_lists_what_it_lost(tmp_path, capsys):
    cfg = make_project(tmp_path)
    q = tmp_path / "q.jsonl"
    q.write_text(
        json.dumps({"id": "a", "q": "alpha", "relevant": ["notes:a.md"]})
        + "\n"
        + json.dumps({"id": "b", "q": "beta", "relevant": ["notes:b.md"]})
        + "\n"
    )
    capsys.readouterr()
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword", "--json"]) == 0
    before = json.loads(capsys.readouterr().out)
    assert before["reference"] is None and before["modes"]["keyword"]["questions"]["a"]["rank"] == 1
    # an edit later makes "alpha" miss its passage
    before["modes"]["keyword"]["questions"]["c"] = {"rank": 1}
    base = tmp_path / "before.json"
    base.write_text(json.dumps(before))
    (tmp_path / "notes" / "a.md").write_text("# Gamma\n\nThe gamma release ships on Friday.\n")
    assert main(["--config", cfg, "sync"]) == 0
    capsys.readouterr()
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword", "--baseline", str(base)]) == 0
    out = capsys.readouterr().out
    assert "- keyword: lost 1, gained 0" in out and "lost: a" in out
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword", "--baseline", str(base), "--max-lost", "0"]) == 1
    assert "lost 1 question(s) against the baseline, more than 0" in capsys.readouterr().err
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword", "--baseline", str(base), "--max-lost", "1"]) == 0
    capsys.readouterr()
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword", "--baseline", str(base), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["baseline"]["keyword"]["lost"] == ["a"]


def test_eval_flags_that_cannot_work_stop_before_the_run(tmp_path, capsys):
    cfg = make_project(tmp_path)
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"id": "a", "q": "alpha", "relevant": ["notes:a.md"]}) + "\n")
    junk = tmp_path / "junk.json"
    junk.write_text("[1, 2]")
    for flags, says in [
        (["--max-lost", "0"], "give --baseline too"),
        (["--baseline", str(junk)], "not the --json of an earlier eval"),
        (["--baseline", str(tmp_path / "none.json")], "not the --json of an earlier eval"),
        (["--rrf-k", "0"], "whole numbers of 1 or more"),
        (["--rrf-k", "two"], "whole numbers of 1 or more"),
        (["--rrf-k", "2", "--fusion", "convex"], "add rrf to --fusion"),
    ]:
        capsys.readouterr()
        assert main(["--config", cfg, "eval", str(q), *flags]) == 2, flags
        assert says in capsys.readouterr().err, flags


def test_a_target_that_is_not_in_the_index_fails_the_gates(tmp_path, capsys):
    cfg = make_project(tmp_path)
    q = tmp_path / "q.jsonl"
    q.write_text(
        json.dumps({"id": "a", "q": "alpha", "relevant": ["notes:a.md"]})
        + "\n"
        + json.dumps({"id": "z", "q": "zeta", "relevant": ["notes:zeta.md"]})
        + "\n"
    )
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword"]) == 0, "without gates it only reports"
    capsys.readouterr()
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword", "--gate", "hit@1=0.4"]) == 1
    assert "1 target(s) are not in the index" in capsys.readouterr().err
