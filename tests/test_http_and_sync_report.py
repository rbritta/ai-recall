"""The JSON server over HTTP, the sync report for programs, vectors copied from another index, and a
config read again by `sync --every`."""

import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

from ai_recall import Recall, parse_config
from ai_recall.cli import _reload, main
from ai_recall.config import ConfigError, load_config
from ai_recall.httpserver import Service, make_server, parse_address

from .conftest import CORPUS, FakeEmbedder, make_recall, write

CONFIG = """index = "index/recall.db"

[[sources]]
name = "notes"
kind = "folder"
path = "notes"
"""


def make_config(folder, files=None, text=CONFIG):
    write(folder / "notes", files or {"a.md": "# A\n\nThe alpha meeting is on friday.\n", "b.md": "# B\n\nBeta ships in March.\n"})
    (folder / "recall.toml").write_text(text, encoding="utf-8")
    return folder / "recall.toml"


class Running:
    def __init__(self, service):
        self.service = service
        self.server = make_server(service)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:  # an error answer left open is a ResourceWarning, an error under pytest on Python 3.14
                return e.code, json.loads(e.read())

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.service.close()


@pytest.fixture
def running():
    made = []

    def start(service):
        made.append(Running(service))
        return made[-1]

    yield start
    for r in made:
        r.close()


def opener(path):
    return Recall(load_config(path), log=lambda m: None)


def test_one_index_over_http(tmp_path, running):
    cfg = make_config(tmp_path)
    assert main(["--config", str(cfg), "sync"]) == 0
    s = running(Service(single=cfg, opener=opener))
    status, body = s.call("/search", {"query": "alpha friday"})
    assert status == 200 and body["warnings"] == []
    top = body["results"][0]
    assert top["ref"] == "notes:a.md#L1-L3" and top["key"] == "a.md" and "alpha meeting" in top["text"]
    assert "text" not in s.call("/search", {"query": "alpha", "text": False})[1]["results"][0]
    status, doc = s.call("/open", {"ref": "notes:a.md"})
    assert status == 200 and "alpha meeting" in doc["text"]
    status, src = s.call("/sources", {})
    assert status == 200 and src["sources"][0]["name"] == "notes" and src["sources"][0]["docs"] == 2
    assert s.call("/health")[1]["ok"] is True
    # what a client gets wrong is a 4xx with the reason
    assert s.call("/search", {"query": ""})[0] == 400
    assert s.call("/search", {"query": "x", "k": 0})[0] == 400
    assert s.call("/search", {"query": "x", "mode": "fuzzy"})[0] == 400
    assert s.call("/open", {"ref": "notes:zzz.md"})[0] == 404
    assert s.call("/nope", {})[0] == 404
    assert s.call("/search", {"query": "x", "config": str(tmp_path / "other.toml")})[0] == 404
    assert s.call("/sync", {})[0] == 403, "sync over HTTP only when the server was started with it"


def test_many_indexes_named_by_their_config_and_synced_one_at_a_time(tmp_path, running):
    a = make_config(tmp_path / "teams" / "a")
    b = make_config(tmp_path / "teams" / "b", files={"c.md": "# C\n\nGamma rays.\n"})
    outside = make_config(tmp_path / "elsewhere")
    s = running(Service(allow=[str(tmp_path / "teams" / "*" / "recall.toml")], sync=True, opener=opener))
    assert s.call("/search", {"query": "alpha"})[0] == 400, "with --allow, each request names its index"
    assert s.call("/search", {"query": "alpha", "config": str(outside)})[0] == 404
    status, rep = s.call("/sync", {"config": str(a)})
    assert status == 200 and rep["ok"] and rep["added"] == 2 and rep["sources"] == {"notes": {"docs": 2, "passages": 2}}
    assert s.call("/sync", {"config": str(b)})[1]["added"] == 1
    assert s.call("/search", {"query": "alpha", "config": str(a)})[1]["results"][0]["key"] == "a.md"
    assert s.call("/search", {"query": "gamma", "config": str(b)})[1]["results"][0]["key"] == "c.md"
    assert s.call("/sources", {"config": str(a)})[1]["last_sync"]["added"] == 2
    # a config that appears later is served without a restart
    c = make_config(tmp_path / "teams" / "c")
    assert s.call("/sync", {"config": str(c)})[0] == 200
    assert len(s.call("/health")[1]["indexes"]) == 3


def test_a_sync_already_running_is_waited_for_not_run_again(tmp_path):
    cfg = make_config(tmp_path)
    calls, gate = [], threading.Event()

    def slow_opener(path):
        r = opener(path)
        sync = r.sync

        def waiting(*a, **kw):
            calls.append(1)
            gate.wait(5)
            return sync(*a, **kw)

        r.sync = waiting
        return r

    service = Service(single=cfg, sync=True, opener=slow_opener)
    ix = service.index(None)
    first = []
    t = threading.Thread(target=lambda: first.append(service.sync_index(ix)))
    t.start()
    while not calls:
        time.sleep(0.01)
    second = []
    t2 = threading.Thread(target=lambda: second.append(service.sync_index(ix)))
    t2.start()
    time.sleep(0.2)
    gate.set()
    t.join(5)
    t2.join(5)
    service.close()
    assert len(calls) == 1 and second[0]["shared"] is True and second[0]["added"] == first[0]["added"] == 2


def test_a_search_reads_a_config_that_changed(tmp_path, running):
    cfg = make_config(tmp_path)
    write(tmp_path / "more", {"m.md": "# M\n\nOmega point.\n"})
    assert main(["--config", str(cfg), "sync"]) == 0
    s = running(Service(single=cfg, sync=True, opener=opener))
    assert s.call("/search", {"query": "omega"})[1]["results"] == []
    cfg.write_text(CONFIG + '\n[[sources]]\nname = "more"\nkind = "folder"\npath = "more"\n', encoding="utf-8")
    os.utime(cfg, (time.time() + 5, time.time() + 5))
    assert s.call("/sync", {})[1]["added"] == 1
    assert s.call("/search", {"query": "omega"})[1]["results"][0]["source"] == "more"


def test_parse_address():
    assert parse_address("8493") == ("127.0.0.1", 8493)
    assert parse_address("0.0.0.0:80") == ("0.0.0.0", 80)
    assert parse_address("[::1]:8493") == ("::1", 8493)
    with pytest.raises(ValueError, match="PORT"):
        parse_address("x")


def test_serve_flags_that_need_http(tmp_path):
    cfg = make_config(tmp_path)
    assert main(["--config", str(cfg), "serve", "--sync"]) == 2


def test_sync_json_is_one_object_per_round(tmp_path, capsys):
    cfg = make_config(tmp_path)
    assert main(["--config", str(cfg), "sync", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["added"] == 2 and out["errors"] == [] and out["sources"]["notes"] == {"docs": 2, "passages": 2}
    assert {"at", "changed", "removed", "embedded", "vectors_copied", "missing_vectors", "notes", "seconds"} <= set(out)


def test_vectors_are_copied_from_another_index_before_embedding(tmp_path):
    files = {"security.md": CORPUS["security.md"], "garage.md": CORPUS["garage.md"]}
    donor = make_recall(tmp_path / "donor", [{"name": "d", "kind": "folder", "path": "data"}], files=files)
    donor.sync()
    made = donor.embedder.calls
    assert made
    donor_index = str(donor.store.path)
    donor.close()

    files["pets.md"] = CORPUS["pets.md"]  # one passage the donor never saw
    write(tmp_path / "taker" / "data", files)
    config = parse_config(
        {
            "index": "index.db",
            "embedder": {"kind": "none", "vectors_from": [donor_index, "missing.db", "index.db"]},
            "sources": [{"name": "t", "kind": "folder", "path": "data"}],
        },
        tmp_path / "taker",
    )
    r = Recall(config, log=lambda m: None)
    r.embedder = FakeEmbedder()
    rep = r.sync(embed=False)
    # the same text from the same model: copied, not embedded; the new passage waits for the embedder
    assert rep.copied == 3 and rep.embedded == 0 and r.embedder.calls == 0
    assert any("missing.db: no such file" in n for n in rep.notes)
    assert rep.missing_vectors == 1
    rep = r.sync()
    assert rep.embedded == 1 and rep.copied == 0 and rep.missing_vectors == 0
    assert "vectors copied" not in str(rep)
    assert r.search("automobile", mode="semantic")[0][0].key == "garage.md"

    # vectors of another model are not taken
    other = Recall(
        parse_config(
            {"index": "other.db", "embedder": {"vectors_from": donor_index}, "sources": [{"name": "t", "kind": "folder", "path": "data"}]},
            tmp_path / "taker",
        ),
        log=lambda m: None,
    )
    other.embedder = FakeEmbedder({"model": "concepts-v2"})
    assert other.sync(embed=False).copied == 0

    # a file that is not an index is a note, not an error
    (tmp_path / "taker" / "junk.db").write_bytes(b"not sqlite at all, just bytes" * 10)
    junk = Recall(
        parse_config(
            {"index": "j.db", "embedder": {"vectors_from": "junk.db"}, "sources": [{"name": "t", "kind": "folder", "path": "data"}]},
            tmp_path / "taker",
        ),
        log=lambda m: None,
    )
    junk.embedder = FakeEmbedder()
    rep = junk.sync(embed=False)
    assert not rep.errors and any("junk.db: nothing copied" in n for n in rep.notes)


def test_vectors_from_is_a_path_or_a_list(tmp_path):
    with pytest.raises(ConfigError, match="vectors_from"):
        parse_config({"embedder": {"kind": "none", "vectors_from": 3}}, tmp_path)


def test_sync_every_reads_a_changed_config_again(tmp_path, capsys):
    cfg = make_config(tmp_path)
    r = Recall(load_config(cfg), log=lambda m: None)
    seen = cfg.stat().st_mtime
    same, seen2 = _reload(r, seen, "now")
    assert same is r and seen2 == seen
    cfg.write_text(CONFIG.replace('path = "notes"', 'path = "notes"\ninclude = ["a.md"]'), encoding="utf-8")
    os.utime(cfg, (seen + 5, seen + 5))
    fresh, seen3 = _reload(r, seen, "now")
    assert fresh is not r and seen3 == seen + 5 and fresh.sources["notes"].config["include"] == ["a.md"]
    assert "read it again" in capsys.readouterr().err
    # a config that no longer loads is reported, and the one that did goes on
    cfg.write_text("index = 3\n[[sources]]\nname = 'x'\nkind = 'nope'\n", encoding="utf-8")
    os.utime(cfg, (seen + 10, seen + 10))
    kept, seen4 = _reload(fresh, seen3, "now")
    assert kept is fresh and seen4 == seen + 10
    assert "cannot be used" in capsys.readouterr().err
    fresh.close()


def test_every_syncs_each_index_the_patterns_match(tmp_path):
    a = make_config(tmp_path / "teams" / "a")
    b = make_config(
        tmp_path / "teams" / "b", text="[[sources]]\nname = 'x'\nkind = 'nope'\n"
    )  # one that cannot load is logged, the rest go on
    logged = []
    service = Service(allow=[str(tmp_path / "teams" / "*" / "recall.toml")], opener=opener, log=logged.append)
    t = threading.Thread(target=service.every, args=(0.05,), daemon=True)
    t.start()
    deadline = time.monotonic() + 10

    def done():
        ix = service.indexes.get(os.path.normcase(str(a.resolve())))
        return ix is not None and ix.last_sync and any(str(b.resolve()) in m for m in logged)

    while time.monotonic() < deadline and not done():
        time.sleep(0.05)
    service.close()
    t.join(5)
    synced = {str(ix.config): ix.last_sync for ix in service.indexes.values()}
    assert synced[str(a.resolve())]["sources"] == {"notes": {"docs": 2, "passages": 2}}
    assert any(str(b.resolve()) in m for m in logged)
