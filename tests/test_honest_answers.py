"""A search says what it could not look at, a call that hangs never holds the process, and what reaches the
model is a link it can follow, never a credential or an address here."""

import io
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from ai_recall import ConfigError, NotFound, Recall, parse_config
from ai_recall.cli import main
from ai_recall.embedders import RecordedEmbedder
from ai_recall.indexing import embed_text
from ai_recall.mcp import Server, _web_link
from ai_recall.net import HttpError, fetch_json
from ai_recall.search import make_ref, parse_ref
from ai_recall.sources.folder import decode

from .conftest import FakeEmbedder, make_recall, write

DOCS = [{"name": "docs", "kind": "folder", "path": "data", "include": ["**/*.md", "**/*.txt"]}]


def rpc(server, method, params=None):
    return server.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})


def call(server, name, args):
    return rpc(server, "tools/call", {"name": name, "arguments": args})["result"]


def started(recall):
    s = Server(lambda: recall, out=io.BytesIO())
    rpc(s, "initialize", {"protocolVersion": "2025-06-18"})
    return s


# what the search did not see ---------------------------------------------------------------------------


def test_passages_without_a_vector_are_named_in_the_answer(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync(embed=False)
    hits, warnings = r.search("credentials rotation")
    assert hits and any("have no vector yet" in w for w in warnings)
    assert all(s["without_vector"] > 0 for s in r.list_sources() if s["name"] == "docs")
    text = call(started(r), "list_sources", {})["content"][0]["text"]
    assert "without a vector yet" in text
    r.sync()
    assert r.search("credentials rotation")[1] == []


def test_an_embedder_switch_halfway_says_what_meaning_covers(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    r.embedder = FakeEmbedder({"model": "concepts-v2"})
    made, _ = r._embed_rows(r.store.missing_vectors(r.embedder.id, limit=1))
    r.store.put_vectors(r.embedder.id, [(row["hash"], np.asarray(v, dtype=np.float16).tobytes()) for row, v in made])
    r.store.bump()
    r.store.commit()
    _, warnings = r.search("credentials rotation")
    assert any("have no vector yet, so search by meaning did not see them" in w for w in warnings)


def test_a_source_never_synced_is_not_silence(tmp_path):
    r = make_recall(tmp_path, DOCS)
    hits, warnings = r.search("credentials")
    assert not hits and warnings == ["docs: never indexed, so not searched (run ai-recall sync)"]
    text = call(started(r), "list_sources", {})["content"][0]["text"]
    assert "never indexed" in text


def test_a_mode_that_cannot_search_a_named_source_says_so(tmp_path):
    (tmp_path / "slow.py").write_text(LIVE, encoding="utf-8")
    sources = DOCS + [
        {"name": "logs", "kind": "folder", "path": "data", "include": ["*.md"], "embed": False},
        {"name": "wiki", "kind": "python", "module": "slow.py", "class": "Live"},
    ]
    r = make_recall(tmp_path, sources)
    r.sync()
    assert "wiki: a live source is searched in hybrid mode only" in r.search("storm", mode="keyword", sources=["wiki"])[1][0]
    assert "logs: searched by words only" in r.search("keys", mode="semantic", sources=["logs"])[1][0]


def test_a_failing_word_search_is_a_warning_not_an_empty_answer(tmp_path, monkeypatch):
    import sqlite3

    r = make_recall(tmp_path, DOCS)
    r.sync()

    def broken(*a, **kw):
        raise sqlite3.OperationalError("fts5: syntax error")

    monkeypatch.setattr(r.store, "keyword", broken)
    assert r.search("credentials", mode="keyword")[1] == ["search by words failed on this query"]


def test_a_query_vector_of_another_size_is_a_warning(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    r.embedder._embed = lambda texts: [np.ones(5, dtype=np.float32) for _ in texts]
    _, warnings = r.search("credentials")
    assert "the embedder now gives 5 dimensions" in warnings[0]
    with pytest.raises(ValueError, match="dimensions"):
        r.search("credentials", mode="semantic")


def test_a_text_never_recorded_costs_only_that_text(tmp_path):
    write(tmp_path / "data", {"a.md": "# A\n\nmotor overheats\n", "b.md": "# B\n\nparking rules\n"})
    vectors = tmp_path / "v.npz"
    cfg = parse_config({"index": "i.db", "sources": DOCS, "embedder": {"kind": "recorded", "path": str(vectors), "model": "m"}}, tmp_path)
    r = Recall(cfg, log=lambda m: None)
    r.sync(embed=False)
    first = next(row for row in r.store.missing_vectors(r.embedder.id) if "motor" in row["text"])
    emb = RecordedEmbedder({"kind": "recorded", "path": str(vectors), "model": "m"}, tmp_path)
    # one passage and one question recorded, the rest not
    for t in (embed_text(first["title"], first["heading"], first["text"]), "motor too hot"):
        emb.vectors[emb.key(t)] = np.ones(4, dtype=np.float32) / 2
    emb.save()
    r.embedder = RecordedEmbedder({"kind": "recorded", "path": str(vectors), "model": "m"}, tmp_path)
    rep = r.sync()
    assert rep.embedded == 1 and any("refused by the embedder" in n for n in rep.notes)
    _, warnings = r.search("what about parking")
    assert warnings == ["search by meaning could not take this query (it has no recorded vector); these results are by words only"]
    assert r.search("motor too hot")[1] == [], "no pause after a query that was not recorded"


# what hangs ----------------------------------------------------------------------------------------------

LIVE = """
import time
from ai_recall.sources import Document

class Live:
    live = True
    timeout = 0.2

    def __init__(self, name, config, root):
        self.hang = config.get("hang", False)

    def search(self, query, limit, since, until):
        while self.hang:
            time.sleep(1)
        return [(Document(key="k", text="storm warning " + query), 1.0)]

    def open(self, key):
        while self.hang:
            time.sleep(1)
        if key == "broken":
            raise RuntimeError("the wiki is down")
        return Document(key=key, text="the page " + key)
"""


def test_a_hung_live_source_is_asked_once_and_never_holds_the_process(tmp_path):
    (tmp_path / "live.py").write_text(LIVE, encoding="utf-8")
    write(tmp_path / "data", {"a.md": "# A\n\nstorm drill on Friday\n"})
    (tmp_path / "recall.toml").write_text(
        '[[sources]]\nname = "docs"\nkind = "folder"\npath = "data"\n\n'
        '[[sources]]\nname = "wiki"\nkind = "python"\nmodule = "live.py"\nclass = "Live"\nhang = true\n',
        encoding="utf-8",
    )
    cfg = str(tmp_path / "recall.toml")
    assert main(["--config", cfg, "sync"]) == 0
    t0 = time.monotonic()
    out = subprocess.run(
        [sys.executable, "-m", "ai_recall", "--config", cfg, "search", "storm", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert out.returncode == 0 and time.monotonic() - t0 < 15, "the process exits though the source never answers"
    answer = json.loads(out.stdout)
    assert answer["results"] and "did not answer" in answer["warnings"][0]

    r = Recall(
        parse_config(
            {
                "index": ".recall/index.db",
                "sources": [{"name": "wiki", "kind": "python", "module": "live.py", "class": "Live", "hang": True}],
            },
            tmp_path,
        ),
        log=lambda m: None,
    )
    r.search("storm")
    t0 = time.monotonic()
    _, warnings = r.search("storm")
    assert time.monotonic() - t0 < 0.5 and "still answering an earlier search" in warnings[0]
    t0 = time.monotonic()
    with pytest.raises(NotFound, match="did not answer"):
        r.open("wiki:page")
    assert time.monotonic() - t0 < 5


def test_a_live_source_that_fails_to_open_is_a_plain_tool_error(tmp_path):
    (tmp_path / "live.py").write_text(LIVE, encoding="utf-8")
    r = make_recall(tmp_path, DOCS + [{"name": "wiki", "kind": "python", "module": "live.py", "class": "Live"}])
    assert r.open("wiki:home")["text"] == "the page home"
    result = call(started(r), "open", {"ref": "wiki:broken"})
    assert result["isError"] and "could not open it (RuntimeError)" in result["content"][0]["text"]
    assert "the wiki is down" not in result["content"][0]["text"]


class Slow(BaseHTTPRequestHandler):
    """/headers sends a header line a second; /redirect points elsewhere and records the auth it got."""

    seen = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Slow.seen.append((self.path, self.headers.get("Authorization")))
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()
            return
        self.send_response(200)
        try:
            for i in range(30):
                self.send_header(f"X-Slow-{i}", "1")
                self.flush_headers()
                time.sleep(0.3)
            self.end_headers()
        except OSError:
            pass

    def log_message(self, *a):
        pass


@pytest.fixture
def slow():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_the_deadline_covers_the_headers_and_a_redirect_is_not_followed(slow):
    t0 = time.monotonic()
    with pytest.raises(HttpError, match="no complete answer in 0.6 s"):
        fetch_json(slow + "/headers", {"x": 1}, timeout=0.6)
    assert time.monotonic() - t0 < 2
    with pytest.raises(HttpError, match="redirected"):
        fetch_json(slow + "/redirect", {"x": 1}, headers={"Authorization": "Bearer sk-test"})
    assert [p for p, _ in Slow.seen].count("/elsewhere") == 0


# what the model gets -------------------------------------------------------------------------------------


def test_open_with_wide_context_keeps_the_passage_named(tmp_path):
    body = "\n\n".join(f"## Part {i}\n\n" + ("word " * 210).strip() for i in range(30))
    write(tmp_path / "data", {"long.md": "# Long\n\n" + body + "\n"})
    r = make_recall(tmp_path, DOCS, embedder=False)
    r.sync()
    hit = next(h for h in r.search('"Part 20"', mode="keyword")[0] if h.heading.endswith("Part 20"))
    opened = r.open(hit.ref, context=10)
    assert any(c["heading"].endswith("Part 20") for c in opened["chunks"])
    assert opened["truncated"] and opened["next"]
    headings = [c["heading"] for c in opened["chunks"]]
    assert headings[0].endswith(("Part 16", "Part 15")) and headings[-1].endswith(("Part 24", "Part 25"))


def test_wrong_numbers_and_far_times_are_plain_answers(tmp_path):
    r = make_recall(tmp_path, DOCS)
    r.sync()
    s = started(r)
    for args in ({"query": "x", "k": "inf"}, {"query": "x", "k": "nan"}, {"query": "x", "since": "9" * 400 + "d"}):
        result = call(s, "search", args)
        assert result.get("isError"), args


def test_a_key_that_ends_like_a_fragment_round_trips():
    key = "https://git.example.com/app/blob/main/deploy.py#L10"
    ref = make_ref("links", key, None, None, 1)
    assert parse_ref(ref)[:2] == ("links", key)


def test_only_links_outside_this_machine_reach_the_model():
    for local in (
        "http://[::1]/x",
        "http://0.0.0.0:8080/x",
        "http://[fd12::1]/x",
        "http://localhost./x",
        "http://intranet/x",
        "http://nas.lan/x",
        "file:///srv/x",
    ):
        assert _web_link(local) is None, local
    assert _web_link("https://bob:s3cret@wiki.example.com/doc#L3") == "https://wiki.example.com/doc#L3"


def test_a_folder_can_link_each_file_to_its_lines_on_a_git_host(tmp_path):
    write(tmp_path / "data", {"runbooks/deploy.md": "# Deploy\n\nRun the deploy script on Fridays.\n"})
    uri = "https://git.example.com/docs/blob/main/{key}#L{start}-L{end}"
    r = make_recall(tmp_path, [{**DOCS[0], "uri": uri}], embedder=False)
    r.sync()
    hit = r.search("deploy fridays", mode="keyword")[0][0]
    assert hit.uri == "https://git.example.com/docs/blob/main/runbooks/deploy.md#L1-L3"
    assert call(started(r), "search", {"query": "deploy fridays"})["structuredContent"]["results"][0]["uri"] == hit.uri


# configuration -------------------------------------------------------------------------------------------


def test_the_index_folder_stays_out_of_git(tmp_path):
    r = make_recall(tmp_path, [{**DOCS[0]}], embedder=False)
    r.close()
    cfg = parse_config({"sources": DOCS}, tmp_path)
    Recall(cfg).close()
    assert (tmp_path / ".recall" / ".gitignore").read_text() == "*\n"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ({"name": "d", "kind": "folder", "path": "${NO_SUCH_DIR_VAR}/notes"}, "NO_SUCH_DIR_VAR, which is not set"),
        ({"name": "d", "kind": "folder", "path": "data", "max_bytes": -1}, "max_bytes is a whole number"),
        ({"name": "d", "kind": "folder", "path": "data", "join": "keyword"}, "unknown key 'join'"),
        ({"name": "t", "kind": "jsonl", "path": "t.jsonl", "text": 5}, "text is text, not 5"),
        ({"name": "t", "kind": "jsonl", "path": "t.jsonl", "window": {"gap": "20 min"}}, "gap is a number"),
        ({"name": "w", "kind": "http", "url": "http://x", "timeout": "ten"}, "timeout is a number"),
    ],
)
def test_wrong_values_are_refused_by_name(tmp_path, monkeypatch, source, message):
    monkeypatch.delenv("NO_SUCH_DIR_VAR", raising=False)
    with pytest.raises(ConfigError, match=message):
        Recall(parse_config({"index": "i.db", "sources": [source]}, tmp_path))


def test_a_wrong_embedder_batch_is_refused():
    with pytest.raises(ConfigError, match="batch is a whole number"):
        parse_config({"embedder": {"kind": "openai", "url": "http://x", "model": "m", "batch": 0.5}}, ".")


def test_serve_stops_before_the_handshake_when_a_source_is_not_there(tmp_path, capsys, monkeypatch):
    (tmp_path / "recall.toml").write_text('[[sources]]\nname = "notes"\nkind = "folder"\npath = "nowhere"\n', encoding="utf-8")
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(b"")))
    assert main(["serve", "--config", str(tmp_path / "recall.toml")]) == 2
    assert "nowhere is not a folder" in capsys.readouterr().err


def test_a_windows_1252_file_keeps_its_accents():
    assert decode("Caf\u00e9 cr\u00e8me br\u00fbl\u00e9e".encode("cp1252")) == "Caf\u00e9 cr\u00e8me br\u00fbl\u00e9e"
    assert decode("Caf\u00e9".encode("utf-8") + b"\xc3") == "Caf\u00e9\ufffd", "one broken byte does not make UTF-8 into cp1252"
