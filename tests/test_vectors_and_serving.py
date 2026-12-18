"""Vectors per embedder, an embedder that fails or refuses, fusion edge cases, and what the MCP server hands
the model: arguments of the wrong type, errors in general words, and no local path or address."""

import io
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ai_recall import ConfigError, Recall
from ai_recall.cli import main
from ai_recall.embedders import EmbedderError, make_embedder
from ai_recall.evaluate import Question, check_gates, missing_targets, report_markdown, run_eval
from ai_recall.mcp import Server
from ai_recall.search import fuse
from ai_recall.store import IndexTooNew, Store

from .conftest import CORPUS, FakeEmbedder, make_recall, write

DOCS = [{"name": "docs", "kind": "folder", "path": "data", "include": ["**/*.md", "**/*.txt"]}]


def rpc(server, method, params=None, id_=1):
    return server.handle({"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}})


def call(server, name, args):
    return rpc(server, "tools/call", {"name": name, "arguments": args})["result"]


def started(recall):
    s = Server(lambda: recall, out=io.BytesIO())
    rpc(s, "initialize", {"protocolVersion": "2025-06-18"})
    return s


# fusion -----------------------------------------------------------------------------------------------


def test_a_list_with_one_item_counts_for_that_item():
    # the exact code only one passage has: words found it alone, meaning ranks it in the middle
    lists = {"keyword": [("a", 7.0)], "semantic": [("b", 0.9), ("a", 0.5), ("c", 0.1)]}
    scores, _ = fuse(lists, weights={"keyword": 0.4, "semantic": 0.6})
    assert max(scores, key=scores.get) == "a"
    tied, _ = fuse({"keyword": [("x", 3.0), ("y", 3.0)], "semantic": [("y", 0.9), ("z", 0.1)]})
    assert tied["x"] > tied["z"], "found by words, even in a tie, beats not found by words"


def test_rank_fusion_is_weighted_and_its_constant_is_a_setting():
    lists = {"keyword": [("a", 9.0), ("b", 1.0)], "semantic": [("b", 0.9), ("a", 0.1)]}
    even, _ = fuse(lists, "rrf", {"keyword": 0.5, "semantic": 0.5})
    assert even["a"] == pytest.approx(even["b"])
    leaning, _ = fuse(lists, "rrf", {"keyword": 0.4, "semantic": 0.6})
    assert leaning["b"] > leaning["a"]
    sharp, _ = fuse(lists, "rrf", {"keyword": 0.4, "semantic": 0.6}, rrf_k=1)
    assert sharp["b"] - sharp["a"] > leaning["b"] - leaning["a"]
    with pytest.raises(ValueError, match="fusion"):
        fuse(lists, "borda")


def test_a_live_source_weighs_like_words_when_there_is_no_meaning(tmp_path):
    r = make_recall(tmp_path, DOCS + [{"name": "wiki", "kind": "http", "url": "http://127.0.0.1:9/s"}], embedder=False)
    try:
        assert r.weights(["wiki"], meaning=False)["wiki"] == pytest.approx(0.4)
        assert r.weights(["wiki"], meaning=True)["wiki"] == pytest.approx(0.6)
    finally:
        r.close()


# vectors per embedder ---------------------------------------------------------------------------------


def downgrade_to_v1(path, embedder_id):
    db = sqlite3.connect(path)
    db.executescript(
        """CREATE TABLE v1(hash TEXT PRIMARY KEY, v BLOB NOT NULL);
           INSERT INTO v1 SELECT hash, v FROM vectors;
           DROP TABLE vectors; ALTER TABLE v1 RENAME TO vectors; DROP TABLE refused;"""
    )
    db.execute("UPDATE meta SET value='1' WHERE key='schema'")
    db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('embedder', ?)", (json.dumps(embedder_id),))
    db.commit()
    db.close()


def test_an_index_from_0_1_keeps_its_vectors(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    eid, path = r.embedder.id, r.store.path
    r.close()
    downgrade_to_v1(path, eid)

    r = make_recall(tmp_path, DOCS)
    try:
        assert r.store.get_meta("schema") == 2
        rep = r.sync()
        assert rep.embedded == 0 and rep.missing_vectors == 0, "nothing is embedded again"
        assert r.search("automobile", mode="semantic")[0][0].key == "garage.md"
    finally:
        r.close()
    db = sqlite3.connect(path)
    db.execute("UPDATE meta SET value='99' WHERE key='schema'")
    db.commit()
    db.close()
    with pytest.raises(IndexTooNew, match="newer ai-recall"):
        Store(path)


class Picky(FakeEmbedder):
    """Refuses any text with REFUSE in it, the way an endpoint refuses a text over its length."""

    def _embed(self, texts):
        if any("REFUSE" in t for t in texts):
            raise EmbedderError("HTTP 413 too long", per_input=True)
        return super()._embed(texts)


def test_a_passage_the_embedder_refuses_is_set_aside_and_the_rest_go_on(tmp_path):
    files = dict(CORPUS, **{"long.md": "# Long\n\nREFUSE this one, it is too long for the model.\n"})
    r = make_recall(tmp_path, DOCS, files=files)
    r.embedder = Picky()
    try:
        rep = r.sync()
        assert not rep.errors and rep.missing_vectors == 0
        assert r.store.count_refused(r.embedder.id) == 1
        assert any("refused" in n for n in rep.notes)
        calls = r.embedder.calls
        assert r.sync().embedded == 0 and r.embedder.calls == calls, "a refused text is not sent again"
        assert "long.md" in [h.key for h in r.search("REFUSE", mode="keyword")[0]], "words still find it"
    finally:
        r.close()


class Down(FakeEmbedder):
    def _embed(self, texts):
        self.calls += 1
        raise EmbedderError("http://10.0.0.7:8479/v1/embeddings: URLError: refused")


def test_an_embedder_down_at_query_time_costs_one_try_and_leaks_nothing(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    r.embedder = Down({"model": "concepts-v1"})
    logged = []
    r.log = logged.append
    try:
        hits, warnings = r.search("rotate the API credentials")
        assert hits and warnings == [Recall.MEANING_DOWN]
        r.search("storm")
        assert r.embedder.calls == 1, "for a while after a failure, searches do not wait on it again"
        assert any("10.0.0.7" in line for line in logged), "the address goes to the log"
        s = started(r)
        out = call(s, "search", {"query": "storm", "mode": "semantic"})
        assert out["isError"] and "10.0.0.7" not in json.dumps(out)
    finally:
        r.close()


def test_an_index_embedded_by_another_model_says_so(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    r.embedder = FakeEmbedder({"model": "concepts-v2"})
    try:
        hits, warnings = r.search("physician")
        assert hits is not None and any("another model" in w for w in warnings)
        with pytest.raises(ValueError, match="another model"):
            r.search("physician", mode="semantic")
    finally:
        r.close()


def test_switching_embedders_keeps_the_old_vectors_until_the_new_set_is_complete(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    old = r.embedder.id
    r.embedder = Down({"model": "concepts-v2"})
    try:
        rep = r.sync()
        assert rep.errors and r.store.vector_embedders() == [old], "a failed switch leaves the old vectors"
        r.embedder = FakeEmbedder({"model": "concepts-v2"})
        assert not r.sync().errors and r.store.vector_embedders() == [r.embedder.id]
    finally:
        r.close()


# embedder over HTTP -----------------------------------------------------------------------------------


class Odd(BaseHTTPRequestHandler):
    """/html answers a web page; /slow sends a byte every 0.2 s, forever."""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        if self.path == "/html":
            self.wfile.write(b"<html>login</html>")
            return
        try:
            for _ in range(100):
                self.wfile.write(b" ")
                self.wfile.flush()
                time.sleep(0.2)
        except OSError:
            pass

    def log_message(self, *a):
        pass


@pytest.fixture
def odd():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Odd)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_an_embedder_answering_html_or_a_trickle_is_an_embedder_error(odd):
    with pytest.raises(EmbedderError, match="not JSON"):
        make_embedder({"kind": "openai", "url": odd + "/html", "model": "m"}).embed(["x"])
    e = make_embedder({"kind": "openai", "url": odd + "/slow", "model": "m", "query_timeout": 0.6})
    t0 = time.monotonic()
    with pytest.raises(EmbedderError, match="no complete answer"):
        e.embed(["x"], query=True)
    assert time.monotonic() - t0 < 3, "the deadline is for the whole answer, not each byte"


def test_an_unset_variable_in_the_embedder_url_is_a_config_error(monkeypatch):
    monkeypatch.delenv("NO_SUCH_HOST_VAR", raising=False)
    with pytest.raises(ConfigError, match="NO_SUCH_HOST_VAR"):
        make_embedder({"kind": "openai", "url": "http://${NO_SUCH_HOST_VAR}/v1/embeddings", "model": "m"})
    with pytest.raises(ConfigError, match="http"):
        make_embedder({"kind": "openai", "url": "127.0.0.1:11434", "model": "m"})


# live sources -----------------------------------------------------------------------------------------

SLOW_LIVE = """
import time
from ai_recall.sources import Document

class Slow:
    live = True
    timeout = 0.1

    def __init__(self, name, config, root):
        self.name = name
        self.seconds = config.get("seconds", 0.5)

    def search(self, query, limit, since, until):
        time.sleep(self.seconds)
        if not self.seconds:
            print("a plugin printing to stdout")
        return [(Document(key="k", text=f"slow answer about {query} from {self.name}"), 1.0)]
"""


def test_live_sources_are_asked_at_once_and_one_that_hangs_is_left_behind(tmp_path):
    (tmp_path / "slow.py").write_text(SLOW_LIVE, encoding="utf-8")
    live = [{"name": f"s{i}", "kind": "python", "module": "slow.py", "class": "Slow", "seconds": 0.5} for i in range(3)]
    r = make_recall(tmp_path, DOCS + live, embedder=False)
    r.sync()
    try:
        t0 = time.monotonic()
        hits, warnings = r.search("storm")
        assert time.monotonic() - t0 < 1.4 and not warnings and {"s0", "s1", "s2"} <= {h.source for h in hits}
        r.sources["s1"].seconds = 4
        t0 = time.monotonic()
        hits, warnings = r.search("storm")
        assert time.monotonic() - t0 < 3.5
        assert warnings == ["s1: the live source did not answer in 2.1 s; the search went on without it"]
        assert "s1" not in {h.source for h in hits}
    finally:
        r.close()


def test_a_plugin_printing_does_not_break_the_protocol(tmp_path, capfd):
    (tmp_path / "slow.py").write_text(SLOW_LIVE, encoding="utf-8")
    live = [{"name": "s", "kind": "python", "module": "slow.py", "class": "Slow", "seconds": 0}]
    r = make_recall(tmp_path, DOCS + live, embedder=False)
    r.sync()
    try:
        out = io.BytesIO()
        s = Server(lambda: r, out=out)
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "storm"}}},
        ]
        s.serve(io.BytesIO(b"\n".join(json.dumps(m).encode() for m in msgs)))
        assert [json.loads(x)["id"] for x in out.getvalue().splitlines()] == [1, 2]
        captured = capfd.readouterr()
        assert "a plugin printing" not in captured.out and "a plugin printing" in captured.err
    finally:
        r.close()


# MCP --------------------------------------------------------------------------------------------------


def test_arguments_of_the_wrong_type_get_a_plain_answer(recall):
    s = started(recall)
    assert not call(s, "search", {"query": "storm", "sources": "docs", "k": None}).get("isError"), "one source sent bare"
    for args, says in [
        ({"query": ["storm"]}, "`query` must be a string"),
        ({"query": "storm", "k": "many"}, "`k` must be an integer"),
        ({"query": "storm", "sources": [1]}, "list of source names"),
        ({"query": "storm", "since": "10"}, "10d"),
        ({}, "`query` is required"),
    ]:
        out = call(s, "search", args)
        assert out["isError"] and says in out["content"][0]["text"], (args, out)
    assert call(s, "search", {"query": "E4012\x00"})["structuredContent"]["results"], "a NUL in the query is a space"
    assert call(s, "open", {"ref": "docs:security.md#L5", "context": "2"}).get("isError") is None


def test_open_sends_the_text_once_and_says_where_more_is(tmp_path):
    files = {"long.md": "# Long\n\n" + "\n\n".join(f"## Part {i}\n\nWords of part {i}." for i in range(12))}
    r = make_recall(tmp_path, DOCS, embedder=False, files=files, search={"max_chars": 200})
    r.sync()
    try:
        doc = r.open("docs:long.md#L5", context=1)
        assert not doc["truncated"] and doc["next"], "more after the window is not a cut"
        assert r.open(doc["next"], context=0)["chunks"][0]["ref"] == doc["next"]
        s = started(r)
        structured = call(s, "open", {"ref": "docs:long.md#L5"})["structuredContent"]
        assert "text" not in structured and structured["chunks"]
        assert f"open {doc['next']}" in call(s, "open", {"ref": "docs:long.md#L5"})["content"][0]["text"]
        assert r.open("docs:long.md", max_chars=60)["truncated"]
    finally:
        r.close()


LEAKY_LIVE = """
from ai_recall.sources import Document

class Links:
    live = True

    def __init__(self, name, config, root):
        pass

    def search(self, query, limit, since, until):
        return [
            (Document(key="web", text="storm report on the wiki", uri="https://wiki.example.com/storm"), 2.0),
            (Document(key="lan", text="storm report on the box", uri="http://192.168.0.9/storm"), 1.0),
        ]
"""


def test_nothing_the_model_gets_names_this_machine(tmp_path):
    (tmp_path / "links.py").write_text(LEAKY_LIVE, encoding="utf-8")
    sources = DOCS + [{"name": "links", "kind": "python", "module": "links.py", "class": "Links"}]
    r = make_recall(tmp_path, sources)
    r.sync()
    r.embedder = Down({"model": "concepts-v1"})
    try:
        s = started(r)
        answers = [
            call(s, "search", {"query": "storm"}),
            call(s, "search", {"query": "storm", "mode": "semantic"}),
            call(s, "open", {"ref": "docs:notes/weather.txt"}),
            call(s, "open", {"ref": "nope:x"}),
            call(s, "list_sources", {}),
        ]
        text = json.dumps(answers)
        for local in (str(tmp_path), str(tmp_path).replace("\\", "/"), "file:", "10.0.0.7", "192.168.0.9", ":\\\\", "/home/", "/tmp/"):
            assert local not in text, local
        uris = {h["ref"]: h.get("uri") for h in answers[0]["structuredContent"]["results"] if h["source"] == "links"}
        assert uris == {"links:web": "https://wiki.example.com/storm", "links:lan": None}, (
            "a web link reaches the model, a LAN one does not"
        )
    finally:
        r.close()


def test_serve_fails_before_the_handshake_when_the_config_cannot_run(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("NO_SUCH_HOST_VAR", raising=False)
    (tmp_path / "recall.toml").write_text(
        '[embedder]\nkind = "openai"\nurl = "http://${NO_SUCH_HOST_VAR}/v1/embeddings"\nmodel = "m"\n', encoding="utf-8"
    )
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(b"")))
    assert main(["serve", "--config", str(tmp_path / "recall.toml")]) == 2
    assert "NO_SUCH_HOST_VAR" in capsys.readouterr().err


# eval -------------------------------------------------------------------------------------------------


def test_eval_says_when_it_measured_something_else(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    questions = [
        Question("keys", "how often are credentials renewed", relevant=["docs:security.md"]),
        Question("gone", "the old plan", relevant=["docs:plan.md", "nope:x.md"]),
    ]
    try:
        assert missing_targets(r, questions) == [
            "gone: docs:plan.md: not in the index",
            "gone: nope:x.md: no source 'nope' in the configuration",
        ]
        r.embedder = Down({"model": "concepts-v1"})
        res = run_eval(r, questions, modes=["keyword", "hybrid"])
        assert res["hybrid"].degraded and not res["keyword"].degraded
        assert res["hybrid"].per_question["keys"]["refs"], "the refs that came back are kept"
        assert check_gates(res, ["hit@10=0"]) == ["hit@10=0: 2 hybrid search(es) came back with warnings"]
        assert check_gates(res, ["keyword.hit@10=0"]) == []
        report = report_markdown(res, questions, missing=missing_targets(r, questions))
        assert "came back with warnings" in report and "McNemar" in report and "not in the index" in report
        with pytest.raises(ValueError, match="METRIC=VALUE"):
            check_gates(res, ["mrr"])
    finally:
        r.close()


def test_eval_without_an_embedder_and_only_semantic_says_so(tmp_path, capsys):
    write(tmp_path / "data", CORPUS)
    (tmp_path / "recall.toml").write_text('[[sources]]\nname = "docs"\nkind = "folder"\npath = "data"\n', encoding="utf-8")
    (tmp_path / "q.jsonl").write_text('{"q": "storm", "contains": "storm"}\n', encoding="utf-8")
    assert main(["eval", str(tmp_path / "q.jsonl"), "--config", str(tmp_path / "recall.toml"), "--modes", "semantic"]) == 2
    assert "nothing left to measure" in capsys.readouterr().err
    assert main(["eval", str(tmp_path / "q.jsonl"), "--config", str(tmp_path / "recall.toml"), "--gate", "mrr"]) == 2
    with pytest.raises(SystemExit):
        main(["open", "docs:x", "--config", str(tmp_path / "recall.toml"), "--context", "-1"])


def test_two_processes_recording_into_one_file_keep_both(tmp_path, stub, monkeypatch):
    s = stub(lambda path, body: {"data": [{"index": i, "embedding": [1.0, float(len(t))]} for i, t in enumerate(body["input"])]})
    monkeypatch.setenv("AI_RECALL_RECORD", "1")
    config = {
        "kind": "recorded",
        "path": "v.npz",
        "model": "m",
        "record_with": {"kind": "openai", "url": s.url + "/v1/embeddings", "model": "m"},
    }
    a, b = make_embedder(config, tmp_path), make_embedder(config, tmp_path)  # both read the file before either wrote
    a.embed(["first text"])
    b.embed(["second, longer text"])
    monkeypatch.delenv("AI_RECALL_RECORD")
    replay = make_embedder(config, tmp_path)
    assert replay.embed(["first text", "second, longer text"]).shape == (2, 2), "neither save dropped the other's vector"


def test_vectors_kept_as_float16_rank_like_float32(tmp_path):
    full = make_recall(tmp_path / "a", DOCS)
    half = make_recall(tmp_path / "b", DOCS, search={"vectors": "float16"})
    for r in (full, half):
        r.sync()
    for q in ("automobile", "physician", "rotate the passwords", "drizzle"):
        assert [h.ref for h in full.search(q, mode="semantic")[0]] == [h.ref for h in half.search(q, mode="semantic")[0]]
    assert [h.ref for h in half.search("automobile", mode="semantic", sources=["docs"], since="1d")[0]]


def test_float16_with_a_narrow_filter_ranks_like_float32():
    """A filter that keeps under half the rows takes the float16 path that converts only those rows."""
    import numpy as np

    from ai_recall.search import VectorIndex

    rng = np.random.default_rng(3)
    vecs = rng.normal(size=(300, 16)).astype(np.float16)
    sources = np.array(["notes" if i % 10 == 0 else "chat" for i in range(300)], dtype=object)
    built = {}
    for dtype in ("float32", "float16"):
        v = VectorIndex(dtype)
        v.BLOCK = 7  # several blocks even on a few rows
        v.ids, v.sources, v.times = np.arange(300, dtype=np.int64), sources, np.zeros(300)
        v.matrix = vecs.astype(np.float32) if dtype == "float32" else vecs
        built[dtype] = v
    for _ in range(20):
        q = rng.normal(size=16).astype(np.float32)
        full, half = (built[d].search(q, 10, sources=["notes"]) for d in ("float32", "float16"))
        assert [i for i, _ in full] == [i for i, _ in half] and all(i % 10 == 0 for i, _ in half)
        assert np.allclose([s for _, s in full], [s for _, s in half], atol=1e-3)
    assert len(built["float16"].search(q, 50, sources=["notes"])) == 30, "never more than the filter keeps"


def test_equal_scores_come_in_the_same_order_on_any_machine(tmp_path, monkeypatch):
    """A file system that lists a folder in another order (Linux does) gives the same ids and the same ties."""
    import os

    import numpy as np

    from ai_recall.search import VectorIndex

    v = VectorIndex()
    v.ids, v.sources, v.times = np.arange(12, dtype=np.int64), np.array(["s"] * 12, dtype=object), np.zeros(12)
    v.matrix = np.ones((12, 4), dtype=np.float32)
    assert [i for i, _ in v.search(np.ones(4, dtype=np.float32), 5)] == [0, 1, 2, 3, 4]

    real_walk = os.walk
    monkeypatch.setattr("ai_recall.sources.folder.os.walk", lambda p: ((f, d[::-1], fs[::-1]) for f, d, fs in real_walk(p)))
    files = {f"{n}.md": "# Leave\n\nThe same words in every file.\n" for n in "dcab"}
    r = make_recall(tmp_path, [{"name": "docs", "kind": "folder", "path": "data", "include": ["*.md"]}], files=files)
    r.sync()
    hits = r.search("same words", mode="keyword")[0]
    r.close()
    # the same text four times is one hit; the order of the others is the same on any machine too
    assert [h.ref.split("#")[0] for h in hits] == ["docs:a.md"]
    assert [ref.split("#")[0] for ref in hits[0].also] == ["docs:b.md", "docs:c.md", "docs:d.md"]
