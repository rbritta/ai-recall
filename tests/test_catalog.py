"""A catalog (a menu, products, people): names said exactly, taught choices, typos, a query plugin."""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from ai_recall import Recall, parse_config
from ai_recall.cli import main
from ai_recall.config import ConfigError, load_config
from ai_recall.httpserver import Service
from ai_recall.mcp import for_model
from ai_recall.search import edit_distance, name_key, why_words
from ai_recall.sources import Document, as_aliases
from ai_recall.store import Busy
from ai_recall.taught import Taught

from .conftest import FakeEmbedder, write
from .test_http_and_sync_report import Running

MENU = [
    {"id": 1, "name": "Flat white", "aliases": "fw | white flat", "desc": "Espresso with steamed milk, small cup"},
    {"id": 2, "name": "Cortado", "aliases": ["gibraltar"], "desc": "Espresso cut with warm milk"},
    {"id": 3, "name": "Latte", "desc": "Espresso with lots of steamed milk"},
    {"id": 4, "name": "Iced latte", "desc": "Latte over ice"},
    {"id": 5, "name": "Mocha", "desc": "Espresso, chocolate and steamed milk"},
]
MENU_SOURCE = {"name": "menu", "kind": "jsonl", "path": "data/menu.jsonl", "title": "name", "text": "{name}\n{desc}", "aliases": "aliases"}


def rows(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")


def catalog(tmp_path, items=MENU, source=MENU_SOURCE, taught=True, search=None, more=()) -> Recall:
    rows(tmp_path / "data" / "menu.jsonl", items)
    data = {"index": "index.db", "sources": [source, *more], "search": search or {}}
    if taught:
        data["taught"] = "taught.jsonl"
    r = Recall(parse_config(data, tmp_path), log=lambda m: None)
    r.embedder = FakeEmbedder()
    r.sync()
    return r


def first(r, query, **kw):
    hits, warnings = r.search(query, **kw)
    assert hits, warnings
    return hits[0].key, hits[0].why


# names --------------------------------------------------------------------------------------------


def test_a_title_or_an_alias_said_exactly_comes_first(tmp_path):
    r = catalog(tmp_path)
    assert first(r, "latte") == ("3", "name")  # not the iced one, though both say latte
    assert first(r, "Gibraltar") == ("2", "alias")
    assert first(r, "FW", mode="keyword") == ("1", "alias")
    assert first(r, "white flat") == ("1", "alias")
    assert first(r, "flat  WHITE!") == ("1", "name")
    # a name is not a meaning: search by meaning has no front
    assert all(h.why not in ("name", "alias") for h in r.search("latte", mode="semantic")[0])
    # a part of a name is not the name
    hits, _ = r.search("flat", mode="keyword")
    assert [h.why for h in hits] == ["all words"]


def test_names_are_kept_only_where_a_source_asks(tmp_path):
    plain = dict(MENU_SOURCE)
    del plain["aliases"]
    r = catalog(tmp_path, source=plain)
    assert not r.store.has_names()
    assert first(r, "latte", mode="keyword")[1] == "all words"
    r.close()
    r = catalog(tmp_path / "exact", source={**plain, "exact": True})
    assert first(r, "latte", mode="keyword") == ("3", "name")


def test_names_follow_the_document(tmp_path):
    r = catalog(tmp_path)
    assert first(r, "gibraltar") == ("2", "alias")
    changed = [dict(m) for m in MENU if m["id"] != 1]
    changed[0]["aliases"] = ["piccolo"]
    rows(tmp_path / "data" / "menu.jsonl", changed)
    r.sync(prune=True)
    assert first(r, "piccolo") == ("2", "alias")
    assert all(h.why != "alias" for h in r.search("gibraltar")[0])
    assert all(h.key != "1" for h in r.search("fw", mode="keyword")[0])
    count = r.store.db.execute("SELECT COUNT(*) FROM names n LEFT JOIN docs d ON d.id = n.doc_id WHERE d.id IS NULL").fetchone()[0]
    assert count == 0


def test_a_name_honors_the_sources_searched(tmp_path):
    write(tmp_path / "data" / "notes", {"n.md": "# Notes\n\nThe latte machine is broken.\n"})
    r = catalog(tmp_path, more=[{"name": "notes", "kind": "folder", "path": "data/notes"}])
    hits, _ = r.search("latte", sources=["notes"])
    assert [h.source for h in hits] == ["notes"]


def test_aliases_and_their_fingerprint():
    assert as_aliases("a | b\nc") == ["a", "b", "c"]
    assert as_aliases(["x", "", None, "y"]) == ["x", "y"]
    assert as_aliases(None) == []
    d = Document(key="k", text="t", aliases=[" a ", "a", "", "b"])
    assert d.aliases == ["a", "b"]
    plain, named = Document(key="k", text="t"), Document(key="k", text="t", aliases=["n"])
    assert plain.fingerprint and plain.fingerprint != named.fingerprint


def test_name_key_and_edit_distance():
    assert name_key("  Cafe\u0301  au-LAIT! ") == "cafe au lait"  # a combining accent is folded away
    assert name_key(None) == ""
    assert edit_distance("latte", "latte", 1) == 0
    assert edit_distance("latte", "late", 1) == 1
    assert edit_distance("mocah", "mocha", 1) == 1  # a swap is one edit
    assert edit_distance("latte", "mocha", 1) > 1
    assert edit_distance("cappucino", "cappuccino", 2) == 1


def test_why_words():
    assert why_words(["steamed", "milk"], {}, "Steamed milk") == "all words"
    assert why_words(["steamed", "cream"], {}, "Steamed milk") == "some words"
    assert why_words(["stemed", "milk"], {"stemed": "steamed"}, "Steamed milk") == "typo"
    assert why_words(["tea"], {}, "Steamed milk") == "meaning"


# taught choices -----------------------------------------------------------------------------------


def test_a_taught_choice_comes_first_and_only_for_that_query(tmp_path):
    r = catalog(tmp_path)
    assert all(h.why != "taught" for h in r.search("the usual")[0])
    line = r.teach("The usual!", "menu:5")
    assert (line["query"], line["ref"], line["event"], line["scope"], line["winner"]) == ("The usual!", "menu:5", "chosen", "", "menu:5")
    hits, _ = r.search("the usual")
    assert (hits[0].key, hits[0].why, hits[0].ranks.get("taught")) == ("5", "taught", 1)
    assert all(h.why != "taught" for h in r.search("usual")[0])  # the whole query, never a word of it
    assert first(r, "the usual", mode="keyword") == ("5", "taught")
    assert r.search("the usual", mode="semantic")[0][0].why != "taught"


def test_how_events_decide(tmp_path):
    r = catalog(tmp_path)

    def winner(query="milky"):
        return r.taught.winner(query, None, lambda s, k: True)

    r.teach("milky", "menu:3")
    r.teach("milky", "menu:5")
    assert winner() is None  # a tie decides nothing
    r.teach("milky", "menu:3")
    assert winner() == ("menu", "3")
    assert r.teach("milky", "menu:5", event="corrected")["winner"] == "menu:5"  # a correction beats a count
    r.teach("milky", "menu:5", event="undone")
    assert winner() == ("menu", "5")  # the chosen one still stands, and so does the correction
    r.teach("milky", "menu:5", event="undone")
    assert winner() == ("menu", "3")  # nothing left of it: the count decides again
    r.teach("milky", "menu:1", event="declared")
    r.teach("milky", "menu:1", event="undone")
    assert winner() == ("menu", "1")  # what was said stands without an item
    r.teach("milky", "menu:1", event="rejected")
    assert winner() == ("menu", "3")
    r.teach("milky", "menu:1", event="chosen", weight=3)
    assert winner() == ("menu", "1")  # after a rejection, a choice counts again


def test_a_scope_comes_before_the_shared_choices(tmp_path):
    r = catalog(tmp_path)
    r.teach("my usual", "menu:2", scope="ana")
    r.teach("my usual", "menu:4")
    assert first(r, "my usual", scope="ana") == ("2", "taught")
    assert first(r, "my usual", scope="ben") == ("4", "taught")
    assert first(r, "my usual") == ("4", "taught")


def test_a_choice_whose_document_is_gone_is_passed_over(tmp_path):
    r = catalog(tmp_path)
    r.teach("cold one", "menu:4", weight=2)
    r.teach("cold one", "menu:3")
    assert first(r, "cold one") == ("4", "taught")
    rows(tmp_path / "data" / "menu.jsonl", [m for m in MENU if m["id"] != 4])
    r.sync(prune=True)
    assert first(r, "cold one") == ("3", "taught")  # the count decides among what is left
    r.teach("cold one", "menu:4", event="undone")  # taking back a choice works after its document is gone


def test_a_correction_whose_document_cannot_be_shown_decides_nothing(tmp_path):
    r = catalog(tmp_path)
    r.teach("the milky one", "menu:1", weight=3)
    r.teach("the milky one", "menu:3", event="corrected")
    assert first(r, "the milky one") == ("3", "taught")
    rows(tmp_path / "data" / "menu.jsonl", [m for m in MENU if m["id"] != 3])
    r.sync(prune=True)
    # not the document it was corrected away from
    assert all(h.why != "taught" for h in r.search("the milky one")[0])


def test_a_rejection_in_a_scope_holds_against_the_shared_choices(tmp_path):
    r = catalog(tmp_path)
    r.teach("my usual", "menu:2", weight=3)
    r.teach("my usual", "menu:2", event="rejected", scope="ana")
    assert first(r, "my usual", scope="ben") == ("2", "taught")
    assert all(h.why != "taught" for h in r.search("my usual", scope="ana")[0])
    r.teach("my usual", "menu:2", scope="ana")  # she takes it back
    assert first(r, "my usual", scope="ana") == ("2", "taught")


def test_a_key_with_a_hash_is_taught_whole(tmp_path):
    items = [*MENU, {"id": "C#notes", "name": "Notes on C sharp", "desc": "A language"}]
    r = catalog(tmp_path, items=items)
    assert r.teach("the language", "menu:C#notes")["winner"] == "menu:C#notes"
    assert first(r, "the language") == ("C#notes", "taught")
    r.teach("the passage", "menu:5#L1-L2")  # a passage's ref teaches its document
    assert first(r, "the passage") == ("5", "taught")


def test_teaching_needs_a_log_and_a_known_source(tmp_path):
    r = catalog(tmp_path, taught=False)
    with pytest.raises(ConfigError, match="taught"):
        r.teach("x", "menu:1")
    r.close()
    r = catalog(tmp_path / "b")
    with pytest.raises(ValueError, match="no source"):
        r.teach("x", "nowhere:1")
    with pytest.raises(ValueError, match="event"):
        r.teach("x", "menu:1", event="liked")
    with pytest.raises(ValueError, match="query"):
        r.teach(" !! ", "menu:1")
    with pytest.raises(ValueError, match="weight"):
        r.teach("x", "menu:1", weight=0)
    with pytest.raises(ValueError, match="no such document"):
        r.teach("x", "menu:99")


def test_the_log_is_read_again_when_another_process_writes_it(tmp_path):
    log = tmp_path / "taught.jsonl"
    reader, writer = Taught(log), Taught(log)
    assert reader.winner("tea", None, lambda s, k: True) is None
    writer.add("tea", "menu:1")
    with open(log, "a", encoding="utf-8") as fh:
        fh.write('{"query": "tea", "ref": "menu:2", "event": "chos\n')  # cut short by a crash
        fh.write('{"query": "tea", "ref": "menu", "event": "chosen"}\n')  # no key
        fh.write('{"query": "tea", "ref": "menu:3", "event": "chosen", "weight": "lots"}\n')  # a bad weight counts once
    assert reader.winner("tea", None, lambda s, k: True) is None  # menu:1 and menu:3 tie
    writer.add("tea", "menu:1", weight=2)
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[-1])["weight"] == 2
    assert reader.winner("TEA", None, lambda s, k: True) == ("menu", "1")


# typos --------------------------------------------------------------------------------------------


def test_a_misspelled_word_is_searched_as_the_closest_one_when_asked(tmp_path):
    r = catalog(tmp_path)
    assert r.search("chocolatte", mode="keyword")[0] == []
    r.close()
    r = catalog(tmp_path / "typos", search={"typos": True})
    assert first(r, "chocolatte", mode="keyword") == ("5", "typo")
    assert first(r, "mocah", mode="keyword") == ("5", "typo")
    assert r.search("moc", mode="keyword")[0] == []  # too short to guess
    assert r.search("xyzzyx", mode="keyword")[0] == []
    calls = []
    words_like = r.store.words_like
    r.store.words_like = lambda *a: calls.append(a) or words_like(*a)
    r.search("chocolatte", mode="keyword")
    assert calls == []  # remembered until the index changes
    r.close()
    # a word in most passages is too common to search, so it is no fix either
    filler = [{"id": 100 + i, "name": f"Shot {i}", "desc": f"espresso number {i}"} for i in range(40)]
    r = catalog(tmp_path / "common", items=MENU + filler, search={"typos": True})
    assert r.search("espreso", mode="keyword")[0] == []
    assert first(r, "chocolatte", mode="keyword") == ("5", "typo")


# the query plugin ---------------------------------------------------------------------------------

PLUGIN = """
    import re

    class Plugin:
        def __init__(self, search, root):
            self.drop = search.get("drop", "iced")

        def rewrite(self, query):
            if "boom" in query:
                raise RuntimeError("bad day")
            if "number" in query:
                return 42
            if "nothing" in query:
                return None
            return re.sub(r"\\d+\\s*(ml|g)\\b", " ", query)

        def rerank(self, query, hits):
            if "broken" in query:
                return ["not a hit"]
            return [h for h in hits if not h.title.lower().startswith(self.drop)]
"""


def with_plugin(tmp_path, code=PLUGIN, **search):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "plug.py").write_text(textwrap.dedent(code), encoding="utf-8")
    return catalog(tmp_path, search={"plugin": "plug.py", **search})


def test_a_plugin_rewrites_the_query_and_reorders_the_hits(tmp_path):
    r = with_plugin(tmp_path)
    assert first(r, "latte 300 ml") == ("3", "name")
    assert all(h.key != "4" for h in r.search("latte", k=10)[0])  # the plugin drops the iced one
    r.teach("mocha 100 g", "menu:2")
    assert first(r, "mocha 250g") == ("2", "taught")  # one query, as the plugin says it
    assert json.loads((tmp_path / "taught.jsonl").read_text(encoding="utf-8"))["query"] == "mocha 100 g"
    assert first(r, "nothing latte")[0] in {"3", "4"}  # None: searched as written


def test_a_plugin_that_fails_costs_a_warning_not_the_search(tmp_path):
    r = with_plugin(tmp_path)
    hits, warnings = r.search("boom latte")
    assert hits and "plugin failed" in warnings[0]
    hits, warnings = r.search("number latte")
    assert hits and "did not return text" in warnings[0]
    hits, warnings = r.search("broken latte")
    assert hits and "search's own order" in warnings[0]


def test_a_plugin_is_checked_when_the_index_opens(tmp_path):
    with pytest.raises(ConfigError, match="no file"):
        catalog(tmp_path / "a", search={"plugin": "missing.py"})
    with pytest.raises(ConfigError, match="no class"):
        with_plugin(tmp_path / "b", plugin_class="Nope")
    with pytest.raises(ConfigError, match="rewrite or rerank"):
        with_plugin(tmp_path / "c", code="class Plugin:\n    def __init__(self, search, root):\n        pass\n")
    r = with_plugin(
        tmp_path / "d",
        code="class Other:\n    def __init__(self, s, r):\n        pass\n    def rerank(self, q, hits):\n        return None\n",
        plugin_class="Other",
    )
    assert r.search("latte")[0]
    # a plugin that cannot be loaded is a configuration error with its reason, and leaves nothing behind
    with pytest.raises(ConfigError, match="failed to load: ModuleNotFoundError"):
        with_plugin(tmp_path / "e", code="import no_such_module_here\n")
    assert not [m for m in sys.modules if m.startswith("ai_recall_query_plugin_")]
    with pytest.raises(ConfigError, match=r"Plugin\(search, root\) failed"):
        with_plugin(tmp_path / "f", code="class Plugin:\n    def __init__(self, s, r):\n        raise RuntimeError('no')\n")
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "plug.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a .py file"):
        catalog(tmp_path / "g", search={"plugin": "plug.txt"})


def test_a_plugin_runs_once_however_often_the_index_is_opened(tmp_path):
    import builtins

    code = "import builtins\nbuiltins.ai_recall_test_runs = getattr(builtins, 'ai_recall_test_runs', 0) + 1\n"
    (tmp_path / "plug.py").write_text(code + textwrap.dedent(PLUGIN), encoding="utf-8")
    builtins.ai_recall_test_runs = 0
    try:
        for _ in range(3):
            catalog(tmp_path, search={"plugin": "plug.py"}).close()
        assert builtins.ai_recall_test_runs == 1
    finally:
        del builtins.ai_recall_test_runs


def test_what_the_plugin_drops_takes_nothing_else_with_it(tmp_path):
    items = [
        {"id": 1, "name": "Espresso milk (discontinued)", "desc": "Espresso with a lot of warm milk"},
        {"id": 2, "name": "House drink", "desc": "Espresso with a lot of warm milk"},
        {"id": 3, "name": "Tea", "desc": "Black tea"},
    ]
    source = {**MENU_SOURCE, "text": "{desc}"}
    code = "class Plugin:\n    def __init__(self, s, r):\n        pass\n    def rerank(self, q, hits):\n        return [h for h in hits if 'discontinued' not in h.title]\n"
    (tmp_path / "plug.py").write_text(code, encoding="utf-8")
    r = catalog(tmp_path, items=items, source=source, search={"plugin": "plug.py"})
    hits, _ = r.search("warm milk", mode="keyword")
    assert [h.key for h in hits] == ["2"]  # without the plugin, 2 is folded under 1
    r.close()
    plain = catalog(tmp_path / "plain", items=items, source=source)
    hits, _ = plain.search("warm milk", mode="keyword")
    assert len(hits) == 1 and hits[0].also


def test_a_plugin_returns_only_what_it_was_given(tmp_path):
    code = textwrap.dedent("""
        class Plugin:
            def __init__(self, s, r):
                pass

            def rerank(self, q, hits):
                return hits[:1] * 3 + hits[1:]
    """)
    r = with_plugin(tmp_path, code=code)
    hits, _ = r.search("espresso milk", k=10)
    assert len({(h.source, h.key, h.location) for h in hits}) == len(hits)


# over the wire ------------------------------------------------------------------------------------


@pytest.fixture
def running():
    made = []

    def start(service):
        made.append(Running(service))
        return made[-1]

    yield start
    for r in made:
        r.close()


def test_teach_and_scope_over_http_and_the_cli(tmp_path, running, capsys, monkeypatch):
    rows(tmp_path / "data" / "menu.jsonl", MENU)
    cfg = tmp_path / "recall.toml"
    cfg.write_text(
        'index = "index.db"\ntaught = "taught.jsonl"\n\n[embedder]\nkind = "none"\n\n[[sources]]\nname = "menu"\nkind = "jsonl"\n'
        'path = "data/menu.jsonl"\ntitle = "name"\ntext = "{name}. {desc}"\naliases = "aliases"\n',
        encoding="utf-8",
    )
    assert main(["--config", str(cfg), "sync"]) == 0
    assert main(["--config", str(cfg), "teach", "my usual", "menu:2", "--scope", "ana"]) == 0
    assert "finds menu:2 first" in capsys.readouterr().out
    assert main(["--config", str(cfg), "teach", "tie", "menu:1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["winner"] == "menu:1"
    assert main(["--config", str(cfg), "teach", "tie", "menu:3"]) == 0
    assert "decides nothing yet" in capsys.readouterr().out
    assert main(["--config", str(cfg), "search", "my usual", "--scope", "ana", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["why"] == "taught"

    def opener(path):
        return Recall(load_config(path), log=lambda m: None)

    closed = running(Service(single=cfg, opener=opener))
    status, body = closed.call("/teach", {"query": "x", "ref": "menu:1"})
    assert status == 403
    open_ = running(Service(single=cfg, opener=opener, teach=True))
    status, body = open_.call("/teach", {"query": "the cold one", "ref": "menu:4", "event": "declared", "scope": "ben"})
    assert (status, body["winner"], body["event"]) == (200, "menu:4", "declared")
    status, body = open_.call("/search", {"query": "the cold one", "scope": "ben"})
    assert (status, body["results"][0]["key"], body["results"][0]["why"]) == (200, "4", "taught")
    assert open_.call("/teach", {"query": "", "ref": "menu:4"})[0] == 400
    assert open_.call("/teach", {"query": "x"})[0] == 400
    assert open_.call("/search", {"query": "x", "scope": 7})[0] == 400

    def stuck(*a, **kw):
        raise Busy("another process is writing taught.jsonl")

    monkeypatch.setattr(Taught, "add", stuck)
    status, body = open_.call("/teach", {"query": "x", "ref": "menu:1"})
    assert status == 503 and "another process" in body["error"]


def test_names_are_not_made_of_window_titles(tmp_path):
    rows(
        tmp_path / "data" / "chat.jsonl",
        [{"id": i, "chat": "general", "text": f"message {i}", "ts": 1_700_000_000 + i * 4000} for i in range(4)],
    )
    source = {
        "name": "chat",
        "kind": "jsonl",
        "path": "data/chat.jsonl",
        "time": "ts",
        "title": "chat",
        "exact": True,
        "window": {"group": "chat", "gap": 1200},
    }
    r = catalog(tmp_path, items=[], source=source)
    assert not r.store.has_names()


def test_the_index_finds_a_documents_names_by_document(tmp_path):
    r = catalog(tmp_path)
    assert r.store.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'names_doc'").fetchone()


def test_a_quoted_phrase_is_checked_by_its_words(tmp_path):
    r = catalog(tmp_path)
    hits, _ = r.search('"steamed milk"', mode="keyword")
    assert hits and {h.why for h in hits} == {"all words"}


def test_a_log_that_cannot_be_read_costs_a_warning_not_the_search(tmp_path):
    r = catalog(tmp_path)
    (tmp_path / "taught.jsonl").mkdir()  # a folder where the log should be
    hits, warnings = r.search("latte")
    assert hits and any("taught choices could not be read" in w for w in warnings)


def test_a_live_source_cannot_be_taught(tmp_path, stub):
    server = stub(lambda path, body: {"results": []})
    r = catalog(tmp_path, more=[{"name": "wiki", "kind": "http", "url": server.url + "/search"}])
    with pytest.raises(ValueError, match="live source"):
        r.teach("x", "wiki:1")


def test_a_vectors_from_that_cannot_be_resolved_leaves_no_index_open(tmp_path, monkeypatch):
    monkeypatch.delenv("AI_RECALL_TEST_UNSET", raising=False)
    cfg = parse_config(
        {"index": "index.db", "embedder": {"vectors_from": "$AI_RECALL_TEST_UNSET/x.db"}, "sources": [MENU_SOURCE]}, tmp_path
    )
    with pytest.raises(ConfigError, match="AI_RECALL_TEST_UNSET"):
        Recall(cfg, log=lambda m: None)
    assert not (tmp_path / "index.db").exists()  # refused before the index was opened, or made


def test_the_model_does_not_see_why(tmp_path):
    r = catalog(tmp_path)
    hit = r.search("latte")[0][0]
    assert hit.to_dict()["why"] == "name"
    assert "why" not in for_model(hit.to_dict())
