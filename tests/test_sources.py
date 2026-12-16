import json
import sqlite3
import textwrap
from datetime import datetime, timezone

import pytest

from ai_recall import ConfigError, load_config, parse_config
from ai_recall.sources import parse_time
from ai_recall.sources.records import render

from .conftest import make_recall


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_jsonl_records_map_fields_and_templates(tmp_path):
    jsonl(
        tmp_path / "data" / "t.jsonl",
        [
            {"id": 7, "subject": "Printer jam", "body": "Tray two jams", "created_at": "2026-12-01T10:00:00Z"},
            {"id": 8, "subject": "VPN", "body": "Cannot connect", "created_at": 1764583200000},
            "not an object",
        ],
    )
    with (tmp_path / "data" / "t.jsonl").open("a", encoding="utf-8") as f:
        f.write("{broken\n")
    r = make_recall(
        tmp_path,
        [
            {
                "name": "tickets",
                "kind": "jsonl",
                "path": "data/t.jsonl",
                "text": "{subject}\\n{body}",
                "title": "subject",
                "time": "created_at",
                "uri": "https://tickets.example.com/{id}",
            }
        ],
        embedder=False,
        files={},
    )
    rep = r.sync()
    assert rep.added == 2
    hits, _ = r.search("jams", mode="keyword")
    h = hits[0]
    assert (h.ref, h.title, h.uri) == ("tickets:7", "Printer jam", "https://tickets.example.com/7")
    assert h.text == "Printer jam\nTray two jams"
    assert datetime.fromisoformat(h.to_dict()["time"]) == datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    assert r.sources["tickets"].skipped == 2


def test_jsonl_keys_carry_the_file_with_a_glob(tmp_path):
    jsonl(tmp_path / "data" / "a" / "x.jsonl", [{"id": 1, "text": "same id here"}])
    jsonl(tmp_path / "data" / "b" / "y.jsonl", [{"id": 1, "text": "same id there"}])
    r = make_recall(tmp_path, [{"name": "j", "kind": "jsonl", "path": "data/**/*.jsonl"}], embedder=False, files={})
    assert r.sync().added == 2
    assert sorted(h.key for h in r.search("same", mode="keyword")[0]) == ["a/x.jsonl:1", "b/y.jsonl:1"]


def test_chat_records_become_conversation_windows(tmp_path):
    base = 1_764_583_200
    rows = [
        {"id": 1, "chat": "family", "from": "Ann", "text": "is the car fixed?", "ts": base},
        {"id": 2, "chat": "family", "from": "Bob", "text": "yes", "ts": base + 60},
        {"id": 3, "chat": "work", "from": "Cid", "text": "meeting moved", "ts": base + 90},
        {"id": 4, "chat": "family", "from": "Ann", "text": "great, thanks", "ts": base + 120},
        {"id": 5, "chat": "family", "from": "Bob", "text": "dinner at 8?", "ts": base + 7200},
    ]
    jsonl(tmp_path / "data" / "chat.jsonl", rows)
    r = make_recall(
        tmp_path,
        [
            {
                "name": "chat",
                "kind": "jsonl",
                "path": "data/chat.jsonl",
                "title": "from",
                "time": "ts",
                "window": {"group": "chat", "gap": 1200},
            }
        ],
        embedder=False,
        files={},
    )
    assert r.sync().added == 3
    hits, _ = r.search("yes", mode="keyword")
    assert hits[0].ref == "chat:family@1"
    assert hits[0].text == "Ann: is the car fixed?\nBob: yes\nAnn: great, thanks"
    assert hits[0].title == "family"
    jsonl(tmp_path / "data" / "chat.jsonl", rows + [{"id": 6, "chat": "family", "from": "Ann", "text": "sure", "ts": base + 7260}])
    rep = r.sync()
    assert (rep.added, rep.changed, rep.unchanged) == (0, 1, 2), "only the open window changes"


def test_sqlite_source_reads_a_query(tmp_path):
    (tmp_path / "data").mkdir()
    db = sqlite3.connect(tmp_path / "data" / "m.db")
    db.execute("CREATE TABLE m(id INTEGER, body TEXT, who TEXT, at INTEGER)")
    db.executemany("INSERT INTO m VALUES(?,?,?,?)", [(1, "the invoice was paid", "Ann", 1764583200), (2, "", "Bob", 1764583300)])
    db.commit()
    db.close()
    r = make_recall(
        tmp_path,
        [{"name": "m", "kind": "sqlite", "path": "data/m.db", "query": "SELECT id, body AS text, who AS title, at AS time FROM m"}],
        embedder=False,
        files={},
    )
    assert r.sync().added == 1, "an empty text is skipped"
    assert r.search("invoice", mode="keyword")[0][0].ref == "m:1"


def test_a_plugin_live_source_is_fused_and_a_failing_one_is_a_warning(tmp_path):
    (tmp_path / "plug.py").write_text(
        textwrap.dedent("""
        from ai_recall import Document, LiveSource

        class Source(LiveSource):
            kind = "memory"
            def search(self, query, k, since=None, until=None):
                if self.config.get("broken"):
                    raise RuntimeError("down")
                return [(Document(key="m1", text="the vehicle levy is paid in March", title="memory"), 0.9)]
            def open(self, key):
                return Document(key=key, text="full memory text", title="memory")
    """),
        encoding="utf-8",
    )
    r = make_recall(
        tmp_path,
        [
            {"name": "docs", "kind": "folder", "path": "data"},
            {"name": "mem", "kind": "python", "module": "plug.py"},
            {"name": "bad", "kind": "python", "module": "plug.py", "broken": True},
        ],
    )
    r.sync()
    hits, warnings = r.search("vehicle levy")
    assert "mem:m1" in [h.ref for h in hits]
    assert warnings == ["bad: the live source failed (RuntimeError); the search went on without it"]
    assert r.open("mem:m1")["text"] == "full memory text"
    assert all(h.source != "mem" for h in r.search("vehicle levy", mode="keyword")[0]), "live sources join hybrid only"
    assert {s["name"]: s["live"] for s in r.list_sources()} == {"docs": False, "mem": True, "bad": True}


def test_a_live_source_can_set_its_weight(tmp_path):
    (tmp_path / "plug.py").write_text("from ai_recall import LiveSource\n\nclass Source(LiveSource):\n    pass\n", encoding="utf-8")
    r = make_recall(
        tmp_path,
        [
            {"name": "docs", "kind": "folder", "path": "data"},
            {"name": "meaning", "kind": "python", "module": "plug.py"},
            {"name": "words", "kind": "python", "module": "plug.py", "weight": 0.25},
        ],
        search={"alpha": 0.7},
    )
    w = r.weights(["meaning", "words"])
    assert w == {"keyword": pytest.approx(0.3), "semantic": 0.7, "meaning": 0.7, "words": 0.25}


def test_a_live_source_on_our_scale_joins_our_list(tmp_path):
    (tmp_path / "plug.py").write_text(
        textwrap.dedent("""
        from ai_recall import Document, LiveSource

        class Source(LiveSource):
            def search(self, query, k, since=None, until=None):
                return [(Document(key="w1", text="weak match", title="chat"), -0.5)]
    """),
        encoding="utf-8",
    )
    sources = [{"name": "docs", "kind": "folder", "path": "data"}, {"name": "chat", "kind": "python", "module": str(tmp_path / "plug.py")}]
    r = make_recall(tmp_path, sources)
    r.sync()
    alone = {h.ref: h for h in r.search("rotate the keys", k=20)[0]}
    assert alone["chat:w1"].ranks == {"chat": 1}, "on its own list, its weak score is still the top of that list"

    sources[1]["join"] = "semantic"
    r = make_recall(tmp_path / "j", sources)
    r.sync()
    hits = r.search("rotate the keys", k=20)[0]
    joined = {h.ref: h for h in hits}
    assert "chat" not in joined["chat:w1"].ranks and "semantic" in joined["chat:w1"].ranks
    assert hits[-1].ref == "chat:w1", "its weak cosine now competes with ours"
    with pytest.raises(ConfigError, match="join"):
        make_recall(tmp_path / "bad", [{"name": "chat", "kind": "python", "module": str(tmp_path / "plug.py"), "join": "both"}])


def test_a_source_can_be_searched_by_words_only(tmp_path):
    r = make_recall(
        tmp_path,
        [
            {"name": "docs", "kind": "folder", "path": "data", "include": ["notes/**"]},
            {"name": "logs", "kind": "folder", "path": "data", "include": ["*.md"], "embed": False},
        ],
    )
    rep = r.sync()
    assert rep.missing_vectors == 0 and rep.embedded > 0
    assert r.store.count_missing_vectors(r.embedder.id) > 0, "the log passages have none, and nothing waits for them"
    assert {h.source for h in r.search("keys", mode="semantic")[0]} == {"docs"}
    assert "logs" in {h.source for h in r.search("rotate keys", mode="keyword")[0]}
    # vectors made before the source became words-only stay out of the search by meaning
    before = make_recall(tmp_path, [{"name": "logs", "kind": "folder", "path": "data", "include": ["*.md"]}])
    before.sync()
    before.close()
    assert {h.source for h in r.search("keys", mode="semantic")[0]} == {"docs"}
    with pytest.raises(ConfigError, match="embed"):
        make_recall(tmp_path / "bad", [{"name": "logs", "kind": "folder", "path": "data", "embed": "no"}])


def test_an_indexed_plugin_source(tmp_path):
    (tmp_path / "plug.py").write_text(
        textwrap.dedent("""
        from ai_recall import Document

        class Notes:
            def __init__(self, name, config, root):
                self.items = {"n1": "first note about the puppy", "n2": "second note"}
            def scan(self):
                for k, v in self.items.items():
                    yield k, str(hash(v))
            def load(self, key):
                return Document(key=key, text=self.items[key], kind="record")
    """),
        encoding="utf-8",
    )
    r = make_recall(tmp_path, [{"name": "p", "kind": "python", "module": "plug.py", "class": "Notes"}], embedder=False, files={})
    assert r.sync().added == 2
    assert r.search("puppy", mode="keyword")[0][0].ref == "p:n1"


def test_http_live_source(tmp_path, stub):
    def answer(path, body):
        if path.startswith("/doc"):
            return {"key": "w1", "text": "the whole wiki page", "title": "Wiki"}
        return {
            "results": [
                {"key": "w1", "text": "storm warning for Sunday", "title": "Wiki", "time": "2026-12-01", "score": 0.7},
                {"text": "no key, dropped"},
            ]
        }

    s = stub(answer)
    r = make_recall(
        tmp_path,
        [{"name": "wiki", "kind": "http", "url": s.url + "/search", "open_url": s.url + "/doc", "headers": {"Authorization": "Bearer t"}}],
        embedder=False,
        files={},
    )
    hits, warnings = r.search("storm", since="2026-11-01")
    assert [h.ref for h in hits] == ["wiki:w1"]
    assert warnings == ["wiki: 1 result(s) left out, not a document with a finite score"], "the one without a key"
    path, body, headers = s.requests[0]
    assert body["query"] == "storm" and body["since"] > 0 and headers["Authorization"] == "Bearer t"
    assert r.open("wiki:w1")["text"] == "the whole wiki page"


def test_config_errors_are_clear(tmp_path):
    with pytest.raises(ConfigError, match="name"):
        parse_config({"sources": [{"kind": "folder"}]}, tmp_path)
    with pytest.raises(ConfigError, match="twice"):
        parse_config({"sources": [{"name": "a", "kind": "folder", "path": "."}] * 2}, tmp_path)
    with pytest.raises(ConfigError, match="kind"):
        parse_config({"sources": [{"name": "a", "kind": "ftp"}]}, tmp_path)
    with pytest.raises(ConfigError, match="unknown key 'indx'; did you mean 'index'"):
        parse_config({"indx": "x"}, tmp_path)
    with pytest.raises(ConfigError, match="unknown key 'exlude'; did you mean 'exclude'"):
        parse_config({"sources": [{"name": "a", "kind": "folder", "path": ".", "exlude": ["x"]}]}, tmp_path)
    with pytest.raises(ConfigError, match="needs `query`"):
        parse_config({"sources": [{"name": "a", "kind": "sqlite", "path": "x.db"}]}, tmp_path)
    with pytest.raises(ConfigError, match="window: unknown key 'max_record'"):
        parse_config({"sources": [{"name": "a", "kind": "jsonl", "path": "x", "window": {"max_record": 3}}]}, tmp_path)
    with pytest.raises(ConfigError, match=r"\[search\] alpha: .* not 6"):
        parse_config({"search": {"alpha": 6}}, tmp_path)
    with pytest.raises(ConfigError, match=r"\[search\] per_doc"):
        parse_config({"search": {"per_doc": 1.5}}, tmp_path)
    with pytest.raises(ConfigError, match="fusion"):
        parse_config({"search": {"fusion": "rfr"}}, tmp_path)
    with pytest.raises(ConfigError, match="did you mean 'query_timeout'"):
        parse_config({"embedder": {"kind": "openai", "url": "http://x", "model": "m", "query_timout": 5}}, tmp_path)
    parse_config({"sources": [{"name": "p", "kind": "python", "module": "p.py", "anything": 1}]}, tmp_path)  # a plugin's own keys


def test_a_config_saved_with_a_bom_or_a_windows_path_says_what_to_do(tmp_path):
    (tmp_path / "recall.toml").write_bytes("\ufeffindex = 'x.db'\n".encode("utf-8"))
    assert load_config(tmp_path / "recall.toml").index.name == "x.db"
    (tmp_path / "recall.toml").write_text('index = "C:\\Users\\me\\x.db"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="single quotes"):
        load_config(tmp_path / "recall.toml")
    (tmp_path / "recall.toml").write_text('index = "C:\\notes\\x.db"\n', encoding="utf-8")  # \n is a valid escape
    with pytest.raises(ConfigError, match="single quotes"):
        load_config(tmp_path / "recall.toml")


def test_time_and_render_helpers():
    assert parse_time(1764583200000) == 1764583200
    assert parse_time("1764583200") == 1764583200
    assert parse_time("2026-12-01T10:00:00Z") == 1796119200
    assert parse_time("not a date") is None
    assert render({"a": {"b": "x"}, "n": 3}, "{a.b}-{n}-{missing}") == "x-3-"
    assert render({"a": {"b": "x"}}, "a.b") == "x"


def test_a_folder_without_double_star_patterns_is_not_walked_deeper(tmp_path, monkeypatch):
    from ai_recall.sources.folder import FolderSource

    (tmp_path / "a" / "deep" / "deeper").mkdir(parents=True)
    (tmp_path / "a" / "README.md").write_text("# A", encoding="utf-8")
    (tmp_path / "a" / "deep" / "README.md").write_text("# no", encoding="utf-8")
    (tmp_path / "top.md").write_text("# top", encoding="utf-8")
    src = FolderSource("f", {"path": ".", "include": ["*/README.md", "*.md"]}, tmp_path)
    assert sorted(k for k, _ in src.scan()) == ["a/README.md", "top.md"]
    walked = []
    real_walk = __import__("os").walk
    monkeypatch.setattr("ai_recall.sources.folder.os.walk", lambda p: ((walked.append(f), (f, d, fs))[1] for f, d, fs in real_walk(p)))
    list(src.scan())
    assert not any("deeper" in w for w in walked)


def test_max_age_days_keeps_only_recent_files(tmp_path):
    import os
    import time

    r = make_recall(
        tmp_path,
        [{"name": "logs", "kind": "folder", "path": "data", "max_age_days": 3}],
        embedder=False,
        files={"old.md": "# Old\n\nancient entry\n", "new.md": "# New\n\nfresh entry\n"},
    )
    old = time.time() - 10 * 86400
    os.utime(tmp_path / "data" / "old.md", (old, old))
    r.sync()
    assert [h.key for h in r.search("entry", mode="keyword")[0]] == ["new.md"]
