import os
import time

import pytest

from ai_recall import parse_config
from ai_recall.config import ConfigError
from ai_recall.engine import NotFound
from ai_recall.search import fts_query, make_ref, parse_ref

from .conftest import FakeEmbedder, make_recall


def refs(hits):
    return [h.ref for h in hits]


def test_sync_indexes_and_a_second_sync_changes_nothing(recall):
    stats = {s["name"]: s for s in recall.list_sources()}
    assert stats["docs"]["docs"] == 4
    rep = recall.sync()
    assert (rep.added, rep.changed, rep.removed, rep.unchanged, rep.embedded) == (0, 0, 0, 4, 0)


def test_a_changed_file_is_reindexed_and_a_deleted_one_leaves(recall, tmp_path):
    p = tmp_path / "data" / "pets.md"
    p.write_text("# Pets\n\nThe cat sleeps all day.\n", encoding="utf-8")
    future = time.time() + 5
    os.utime(p, (future, future))
    (tmp_path / "data" / "notes" / "weather.txt").unlink()
    rep = recall.sync()
    assert (rep.changed, rep.removed) == (1, 1)
    hits, _ = recall.search("cat", mode="keyword")
    assert hits and hits[0].key == "pets.md"
    assert not recall.search("drizzle", mode="keyword")[0]


def test_only_new_text_is_embedded(recall, tmp_path):
    before = recall.embedder.calls
    p = tmp_path / "data" / "garage.md"
    p.write_text(p.read_text(encoding="utf-8") + "\nOne more line.\n", encoding="utf-8")
    os.utime(p, (time.time() + 5,) * 2)
    rep = recall.sync()
    assert rep.changed == 1 and rep.embedded == 1
    assert recall.embedder.calls == before + 1


def test_keyword_search_finds_exact_codes_and_cites_lines(recall):
    hits, _ = recall.search("E4012", mode="keyword")
    assert hits[0].ref == "docs:security.md#L8-L10"
    assert hits[0].heading == "Security > Errors"
    assert "E4012" in hits[0].snippet
    assert hits[0].uri.endswith("security.md#L8")


def test_keyword_search_folds_accents_and_ignores_punctuation(tmp_path):
    r = make_recall(
        tmp_path,
        [{"name": "n", "kind": "folder", "path": "data"}],
        embedder=False,
        files={"a.md": "# Caf\u00e9\n\nLe caf\u00e9 cr\u00e8me est servi \u00e0 sept heures.\n"},
    )
    r.sync()
    hits, _ = r.search("cafe creme?!", mode="keyword")
    assert hits and hits[0].key == "a.md"


def test_meaning_finds_a_paraphrase_that_words_miss(recall):
    q = "when do we change the secret keys"
    kw, _ = recall.search("how often are passwords renewed", mode="keyword")
    sem, _ = recall.search("how often are passwords renewed", mode="semantic")
    assert "docs:security.md#L3-L6" not in refs(kw)
    assert sem[0].ref == "docs:security.md#L3-L6"
    hyb, _ = recall.search(q)
    assert hyb[0].ref == "docs:security.md#L3-L6"


def test_hybrid_keeps_what_each_side_finds(recall):
    hits, _ = recall.search("vehicle tax E4012", k=5)
    keys = [h.key for h in hits]
    assert "garage.md" in keys and "security.md" in keys
    both = [h for h in hits if len(h.ranks) == 2]
    assert both, "a hit found by both lists carries both ranks"


def test_per_doc_puts_the_rest_of_one_document_after_the_others(tmp_path):
    files = {"long.md": "\n\n".join(f"## Part {i}\n\nalpha beta gamma {i}" for i in range(8)), "other.md": "# Other\n\nalpha once\n"}
    r = make_recall(tmp_path, [{"name": "n", "kind": "folder", "path": "data"}], embedder=False, files=files, search={"per_doc": 2})
    r.sync()
    keys = [h.key for h in r.search("alpha", k=10, mode="keyword")[0]]
    assert keys[:3].count("long.md") == 2 and "other.md" in keys[:3]
    assert keys.count("long.md") == 8, "its other passages come after, not never"


def test_filters_by_source_and_time(tmp_path):
    r = make_recall(
        tmp_path,
        [{"name": "a", "kind": "folder", "path": "data/a"}, {"name": "b", "kind": "folder", "path": "data/b"}],
        embedder=False,
        files={"a/x.md": "# X\n\nshared word\n", "b/y.md": "# Y\n\nshared word\n"},
    )
    old = time.mktime((2020, 1, 1, 0, 0, 0, 0, 0, -1))
    os.utime(tmp_path / "data" / "a" / "x.md", (old, old))
    r.sync()
    assert {h.source for h in r.search("shared", mode="keyword", sources=["b"])[0]} == {"b"}
    assert {h.source for h in r.search("shared", mode="keyword", since="2021-01-01")[0]} == {"b"}
    assert {h.source for h in r.search("shared", mode="keyword", until="2020-01-01")[0]} == {"a"}
    # an unknown source costs a warning, not the search: the known ones are still searched
    hits, warnings = r.search("shared", mode="keyword", sources=["nope", "b"])
    assert {h.source for h in hits} == {"b"}
    assert warnings == ["unknown source(s): nope; searched the others (known: a, b)"]
    hits, warnings = r.search("shared", mode="keyword", sources=["nope"])
    assert hits == [] and warnings == ["unknown source(s): nope; nothing searched (known: a, b)"]


def test_semantic_mode_without_an_embedder_says_so(tmp_path):
    r = make_recall(tmp_path, [{"name": "n", "kind": "folder", "path": "data"}], embedder=False)
    r.sync()
    with pytest.raises(ValueError, match="needs an embedder"):
        r.search("vehicle", mode="semantic")
    assert r.search("vehicle")[0], "hybrid falls back to words"


def test_changing_the_embedder_remakes_every_vector(recall):
    passages = recall.store.db.execute("SELECT COUNT(DISTINCT hash) FROM chunks").fetchone()[0]
    recall.embedder = FakeEmbedder({"model": "concepts-v2"})
    rep = recall.sync()
    assert rep.embedded == passages
    assert recall.store.count_missing_vectors(recall.embedder.id) == 0
    assert recall.store.vector_embedders() == [recall.embedder.id], "the old set goes once the new one is complete"


def test_refs_round_trip():
    assert make_ref("n", "a/b.md", 3, 9) == "n:a/b.md#L3-L9"
    assert make_ref("n", "a/b.md", 3, 3) == "n:a/b.md#L3"
    assert make_ref("n", "rec:1", ord_=2) == "n:rec:1#c2"
    assert make_ref("n", "rec:1", ord_=1) == "n:rec:1"
    assert parse_ref("n:a/b.md#L3-L9") == ("n", "a/b.md", ("lines", 3, 9))
    assert parse_ref("n:rec:1#c2") == ("n", "rec:1", ("chunk", 2))
    assert parse_ref("n:weird#name.md") == ("n", "weird#name.md", None)
    with pytest.raises(ValueError):
        parse_ref("no-colon")


def test_open_a_ref_with_context_and_a_whole_document(recall):
    doc = recall.open("docs:security.md#L8-L10", context=1)
    assert doc["chunks"][0]["location"] == "L3-L6" and doc["chunks"][-1]["location"] == "L8-L10"
    whole = recall.open("docs:security.md")
    assert whole["title"] == "Security" and whole["text"].startswith("## Keys") and not whole["truncated"]
    with pytest.raises(NotFound):
        recall.open("docs:missing.md")
    with pytest.raises(NotFound, match="no such place"):
        recall.open("docs:security.md#L500")


def test_fts_query_quotes_terms_and_keeps_phrases():
    assert fts_query('rotate "API credentials" Now?') == '"API credentials" OR "rotate" OR "now"'
    assert fts_query("snake_case caf\u00e9") == '"snake case" OR "snake" OR "case" OR "cafe"'
    assert fts_query("the vault", drop={"the"}) == '"vault"'
    assert fts_query("?!") == ""
    assert fts_query("LR-5003") == '"lr 5003" OR "lr" OR "5003"'


def test_common_terms_are_dropped_unless_nothing_would_be_left():
    from ai_recall.search import common_terms

    counts = {"the": 90, "how": 40, "vault": 3}
    assert common_terms(["the", "how", "vault"], counts, 100) == {"the", "how"}
    assert common_terms(["the", "how"], counts, 100) == set()
    assert common_terms(["the"], {"the": 4}, 10) == set(), "a tiny index drops nothing below the floor"


def test_a_snippet_without_matching_lines_skips_the_heading():
    from ai_recall.search import snippet

    assert snippet("## Rules\nNever write to the house file.", "unrelated words") == "Never write to the house file."
    assert snippet("## Rules\nfirst\nthe word here", "word").startswith("... the word here")


def test_a_passage_a_better_hit_already_shows_is_folded_into_it(tmp_path):
    files = {
        "topics/rotation.md": "# Rotation\n\nWe rotate the API credentials every 90 days.\n",
        "people/ana.md": "# Ana\n\n## Notes\n\nWe rotate the API credentials every 90 days.\n",
        "people/bo.md": "# Bo\n\nWe rotate the API credentials every 90 days.\nBo keeps the vault.\n",
        "other.md": "# Other\n\nNothing about it.\n",
    }
    sources = [{"name": "n", "kind": "folder", "path": "data"}]
    r = make_recall(tmp_path, sources, embedder=False, files=files)
    r.sync()
    hits, _ = r.search("rotate credentials", mode="keyword", k=5)
    refs = [h.ref for h in hits]
    # the person's note says nothing the topic does not: it goes under `also` and its place goes on
    folded = [h for h in hits if h.also]
    assert len(folded) == 1 and len(folded[0].also) == 1
    assert len(set(refs) | set(folded[0].also)) == 3, "one of the two copies folded, the note with more kept"
    assert any(h.key == "people/bo.md" for h in hits), "a passage with a line of its own stays"
    assert folded[0].to_dict()["also"] == folded[0].also
    assert "also" not in hits[-1].to_dict() or hits[-1].also

    # the eval credits a target found in a folded hit at the place of the hit that shows its text
    from ai_recall.evaluate import Question, targets_hit

    gone = folded[0].also[0].split("#")[0]
    assert targets_hit(folded[0], Question(id="q", q="x", relevant=[gone]))

    # and with fold = false the list is the raw one
    r2 = make_recall(tmp_path / "raw", sources, embedder=False, files=files, search={"fold": False})
    r2.sync()
    raw, _ = r2.search("rotate credentials", mode="keyword", k=5)
    assert not any(h.also for h in raw) and len(raw) == len(hits) + 1


def test_fold_is_true_or_false_and_index_is_a_path(tmp_path):
    with pytest.raises(ConfigError, match="fold"):
        parse_config({"search": {"fold": 1}}, tmp_path)
    with pytest.raises(ConfigError, match="index"):
        parse_config({"index": 3}, tmp_path)
