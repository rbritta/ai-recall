"""What a bad record, a bad answer or a stale configuration must not do: crash, hang, leak or serve the wrong text."""

import io
import json

import pytest

from ai_recall import Recall, parse_config
from ai_recall.engine import NotFound
from ai_recall.mcp import Server

from .conftest import write


def rpc(server, method, params=None, id_=1):
    return server.handle({"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}})


def call(server, name, args):
    return rpc(server, "tools/call", {"name": name, "arguments": args})["result"]


def test_a_source_taken_out_of_the_config_is_not_served(tmp_path):
    write(tmp_path / "notes", {"plan.md": "# Plan\n\nShip on Friday.\n"})
    write(tmp_path / "private", {"pay.md": "# Pay\n\nThe salary table is CONFIDENTIAL-777.\n"})
    both = [{"name": "notes", "kind": "folder", "path": "notes"}, {"name": "private", "kind": "folder", "path": "private"}]
    r = Recall(parse_config({"index": "i.db", "sources": both}, tmp_path), log=lambda m: None)
    r.sync()
    r.close()

    r = Recall(parse_config({"index": "i.db", "sources": both[:1]}, tmp_path), log=lambda m: None)
    try:
        with pytest.raises(NotFound, match="no source 'private'"):
            r.open("private:pay.md")
        assert [s["name"] for s in r.list_sources()] == ["notes", "private"], "the CLI still shows what sync --prune would drop"
        s = Server(lambda: r, out=io.BytesIO())
        rpc(s, "initialize", {"protocolVersion": "2025-06-18"})
        opened = call(s, "open", {"ref": "private:pay.md"})
        assert opened["isError"] and "CONFIDENTIAL" not in str(opened)
        listed = call(s, "list_sources", {})
        assert "private" not in str(listed)
        assert "No results" in call(s, "search", {"query": "salary CONFIDENTIAL"})["content"][0]["text"]
    finally:
        r.close()


def test_times_before_1970_far_off_or_not_numbers_never_raise():
    from datetime import date, datetime

    from ai_recall.times import iso, parse_time, parse_when

    moon = parse_time("1969-07-20T20:17:00Z")
    assert moon == -14182980 and iso(moon).startswith("1969-07-2")
    assert parse_time("1965-03-01") < 0 and iso(parse_time("1965-03-01")).startswith("1965-03-01")
    assert parse_time(datetime(1950, 1, 1, 12)) < 0 and parse_time(date(2026, 12, 1)) == parse_time("2026-12-01")
    for bad in (1e20, float("nan"), float("inf"), "nan", "1e400", True, "not a date", "2026-13-45"):
        assert parse_time(bad) is None, bad
    for bad in (1e20, float("nan"), "x", None):
        assert iso(bad) is None
    with pytest.raises(ValueError, match="10d"):
        parse_when("10")
    assert parse_when("2026-12-01", end=True) - parse_when("2026-12-01") in (82800, 86400, 90000)  # a day, DST or not


def test_a_record_from_before_1970_is_indexed_with_the_rest(tmp_path):
    (tmp_path / "data").mkdir()
    rows = [
        {"id": 1, "text": "Apollo eleven landed on the moon", "time": "1969-07-20T20:17:00Z"},
        {"id": 2, "text": "A normal note", "time": 1764583200},
    ]
    (tmp_path / "data" / "t.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    r = Recall(
        parse_config({"index": "i.db", "sources": [{"name": "t", "kind": "jsonl", "path": "data/t.jsonl"}]}, tmp_path), log=lambda m: None
    )
    try:
        rep = r.sync()
        assert rep.added == 2 and not rep.errors
        hits, _ = r.search("apollo moon", mode="keyword")
        assert hits[0].to_dict()["time"].startswith("1969-07-2")
        assert [h.ref for h in r.search("apollo moon", mode="keyword", until="1970-01-01")[0]] == ["t:1"]
    finally:
        r.close()


def test_dates_shown_and_dates_filtered_are_the_same_local_day(tmp_path):
    from datetime import datetime

    late = datetime(2026, 12, 1, 22, 30)  # local time: past midnight in UTC for anyone west of Greenwich
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "t.jsonl").write_text(json.dumps({"id": 1, "text": "standup notes", "time": late.isoformat()}), encoding="utf-8")
    r = Recall(
        parse_config({"index": "i.db", "sources": [{"name": "t", "kind": "jsonl", "path": "data/t.jsonl"}]}, tmp_path), log=lambda m: None
    )
    try:
        r.sync()
        s = Server(lambda: r, out=io.BytesIO())
        rpc(s, "initialize", {"protocolVersion": "2025-06-18"})
        shown = call(s, "search", {"query": "standup"})["content"][0]["text"]
        assert "(2026-12-01)" in shown
        assert "standup" in call(s, "search", {"query": "standup", "since": "2026-12-01", "until": "2026-12-01"})["content"][0]["text"]
        assert "No results" in call(s, "search", {"query": "standup", "since": "2026-12-02"})["content"][0]["text"]
    finally:
        r.close()


BAD_LIVE = """
from ai_recall import Document, LiveSource

class Source(LiveSource):
    def search(self, query, k, since=None, until=None):
        return [
            (Document(key="a", text="half an emoji \\ud83d at the end", title="chat", time="1969-06-01T00:00:00Z"), 0.9),
            (Document(key="b", text="a time far off", time=1e20), 0.8),
            (Document(key="c", text="not a number"), float("nan")),
            ("not a document", 0.5),
            (Document(key="d", text="a datetime time", time=__import__("datetime").datetime(2026, 12, 1, 9)), "0.4"),
        ]
"""


def test_a_live_source_answering_garbage_sinks_nothing(tmp_path):
    (tmp_path / "plug.py").write_text(BAD_LIVE, encoding="utf-8")
    write(tmp_path / "data", {"a.md": "# A\n\nThe vehicle levy is paid in March.\n"})
    sources = [{"name": "docs", "kind": "folder", "path": "data"}, {"name": "mem", "kind": "python", "module": "plug.py"}]
    r = Recall(parse_config({"index": "i.db", "sources": sources}, tmp_path), log=lambda m: None)
    try:
        r.sync()
        hits, warnings = r.search("vehicle levy emoji")
        refs = [h.ref for h in hits]
        assert "docs:a.md#L1-L3" in refs and {"mem:a", "mem:b", "mem:d"} <= set(refs)
        assert warnings == ["mem: 2 result(s) left out, not a document with a finite score"]
        out = io.BytesIO()
        s = Server(lambda: r, out=out)
        lines = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "emoji"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "ping"},
        ]
        s.serve(io.BytesIO(b"\n".join(json.dumps(m).encode() for m in lines)))
        replies = [json.loads(x) for x in out.getvalue().splitlines()]
        assert [r_.get("id") for r_ in replies] == [1, 2, 3], "the server answered the search and the next call"
    finally:
        r.close()


def recall_for(tmp_path, sources, **search):
    return Recall(parse_config({"index": "i.db", "sources": sources, "search": search}, tmp_path), log=lambda m: None)


def test_one_broken_source_does_not_stop_the_others(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "chat.db")
    db.execute("CREATE TABLE messages(id, body)")
    db.commit()
    db.close()
    write(tmp_path / "notes", {"a.md": "# A\n\nThe printer is on the second floor.\n"})
    (tmp_path / "t.jsonl").write_text(
        json.dumps({"id": 1, "text": "half an emoji \ud83d"}) + "\n", encoding="utf-8", errors="surrogatepass"
    )
    sources = [
        {"name": "chat", "kind": "sqlite", "path": "chat.db", "query": "SELECT id, body AS text FROM message"},
        {"name": "notes", "kind": "folder", "path": "notes"},
        {"name": "t", "kind": "jsonl", "path": "t.jsonl"},
    ]
    r = recall_for(tmp_path, sources)
    try:
        rep = r.sync()
        assert rep.added == 2, rep
        assert len(rep.errors) == 1 and rep.errors[0].startswith("chat: OperationalError: no such table: message")
        assert r.search("printer", mode="keyword")[0][0].ref == "notes:a.md#L1-L3"
        assert "half an emoji" in r.open("t:1")["text"]
    finally:
        r.close()


def test_a_second_sync_waits_for_the_first_or_says_so(tmp_path):
    write(tmp_path / "notes", {"a.md": "# A\n\nhello\n"})
    r = recall_for(tmp_path, [{"name": "notes", "kind": "folder", "path": "notes"}])
    other = recall_for(tmp_path, [{"name": "notes", "kind": "folder", "path": "notes"}])
    try:
        with other.store.writer():
            rep = r.sync(wait=0.3)
            assert rep.errors == ["another sync is running on this index (i.db); try again when it ends"] and rep.added == 0
        assert r.sync(wait=0.3).added == 1
    finally:
        r.close()
        other.close()


def test_text_that_is_no_longer_readable_leaves_the_index(tmp_path):
    import os
    import time

    write(tmp_path / "notes", {"a.txt": "the wifi password is hunter2\n"})
    r = recall_for(tmp_path, [{"name": "notes", "kind": "folder", "path": "notes", "include": ["*.txt"]}])
    try:
        r.sync()
        p = tmp_path / "notes" / "a.txt"
        p.write_bytes(b"\x00\x01binary now")
        os.utime(p, (time.time() + 5,) * 2)
        rep = r.sync()
        assert rep.removed == 1
        assert not r.search("hunter2", mode="keyword")[0]
    finally:
        r.close()


def test_a_change_in_settings_or_in_a_records_time_is_indexed_again(tmp_path):
    (tmp_path / "t.jsonl").write_text(
        json.dumps({"id": 1, "text": "deploy notes", "created": "2026-11-02T10:00:00Z"}) + "\n", encoding="utf-8"
    )
    src = {"name": "t", "kind": "jsonl", "path": "t.jsonl"}
    r = recall_for(tmp_path, [src])
    r.sync()
    assert r.open("t:1")["time"] is None
    r.close()

    r = recall_for(tmp_path, [dict(src, time="created")])
    try:
        rep = r.sync()
        assert rep.changed == 1, "the new time mapping is applied without touching the file"
        assert r.open("t:1")["time"] is not None
        assert r.search("deploy", mode="keyword", since="2026-11-01")[0]
        (tmp_path / "t.jsonl").write_text(
            json.dumps({"id": 1, "text": "deploy notes", "created": "2026-11-20T10:00:00Z"}) + "\n", encoding="utf-8"
        )
        assert r.sync().changed == 1, "only the time changed, and that is a change"
    finally:
        r.close()


def test_record_keys_stay_put_and_nothing_is_dropped_in_silence(tmp_path):
    exports = tmp_path / "exports"
    exports.mkdir()
    rows = [{"id": 7, "text": "printer jam on floor two"}, {"id": 7, "text": "invoice for the printer"}]
    (exports / "2026-11.jsonl").write_text("\ufeff" + "\n".join(json.dumps(r) for r in rows) + "\nnot json\n[1, 2]\n", encoding="utf-8")
    src = {"name": "t", "kind": "jsonl", "path": "exports/*.jsonl"}
    r = recall_for(tmp_path, [src])
    try:
        rep = r.sync()
        assert rep.added == 2, "a byte order mark does not cost the first record, and a repeated id costs nothing"
        assert sorted(h.key for h in r.search("printer", mode="keyword")[0]) == ["2026-11.jsonl:7", "2026-11.jsonl:7~2"]
        assert any("2 line(s) left out" in n for n in rep.notes) and any("repeat the key" in n for n in rep.notes)
        (exports / "2026-12.jsonl").write_text(json.dumps({"id": 1, "text": "a new month"}) + "\n", encoding="utf-8")
        rep = r.sync()
        assert (rep.added, rep.removed) == (1, 0), "a second file does not rename the keys of the first"
        assert r.open("t:2026-11.jsonl:7")["text"] == "printer jam on floor two"
    finally:
        r.close()


def test_a_slack_export_and_an_empty_glob(tmp_path):
    channel = tmp_path / "export" / "general"
    channel.mkdir(parents=True)
    messages = [{"type": "message", "user": "U1", "text": "the deploy is at five", "ts": "1764583200.000100"}, {"type": "channel_join"}]
    (channel / "2026-12-01.json").write_text(json.dumps(messages, indent=2), encoding="utf-8")
    sources = [
        {"name": "slack", "kind": "jsonl", "path": "export/**/*.json", "id": "ts", "time": "ts", "title": "user"},
        {"name": "none", "kind": "jsonl", "path": "nothing/*.jsonl"},
    ]
    r = recall_for(tmp_path, sources)
    try:
        rep = r.sync()
        assert rep.added == 1 and not rep.errors
        assert r.search("deploy", mode="keyword")[0][0].ref == "slack:general/2026-12-01.json:1764583200.000100"
        assert "none: no documents (check its path and patterns)" in rep.notes
    finally:
        r.close()


def test_folder_patterns_stay_in_their_folder_and_ignore_case(tmp_path):
    from ai_recall.sources.folder import glob_regex

    assert glob_regex("*.md").fullmatch("top.md") and not glob_regex("*.md").fullmatch("secret/pay.md")
    assert glob_regex("**/*.md").fullmatch("top.md") and glob_regex("**/*.md").fullmatch("a/b/c.MD")
    assert glob_regex("sub/*.txt").fullmatch("sub/a.txt") and not glob_regex("sub/*.txt").fullmatch("sub/x/a.txt")
    assert glob_regex("archive/**").fullmatch("archive/") and glob_regex("notes/[!_]*.md").fullmatch("notes/a.md")
    assert not glob_regex("notes/[!_]*.md").fullmatch("notes/_draft.md")

    write(tmp_path / "f", {"top.md": "top", "secret/pay.md": "salary", "sub/a.txt": "sub text", "PLAN.MD": "the plan"})
    r = recall_for(tmp_path, [{"name": "f", "kind": "folder", "path": "f", "include": ["*.md", "sub/*.txt"]}])
    try:
        r.sync()
        assert sorted(s for (s,) in r.store.db.execute("SELECT key FROM docs")) == ["PLAN.MD", "sub/a.txt", "top.md"]
    finally:
        r.close()


def test_files_with_a_byte_order_mark_or_in_utf16_are_read(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "bom.md").write_bytes("﻿# Deploy guide\n\n## Rollback\n\nRun deployctl rollback.\n".encode("utf-8"))
    (folder / "wide.txt").write_bytes("Notes saved by PowerShell 5: the backup runs at night.\n".encode("utf-16"))
    r = recall_for(tmp_path, [{"name": "f", "kind": "folder", "path": "f", "include": ["*.md", "*.txt"]}])
    try:
        assert r.sync().added == 2
        hit = r.search("deployctl", mode="keyword")[0][0]
        assert (hit.title, hit.heading) == ("Deploy guide", "Deploy guide > Rollback")
        assert r.search("backup night", mode="keyword")[0][0].key == "wide.txt"
    finally:
        r.close()


def test_the_parts_of_one_long_line_have_refs_of_their_own(tmp_path):
    sentences = " ".join(f"Clause{i} covers part {i} of the robot." for i in range(120))
    write(tmp_path / "f", {"terms.md": "# Terms\n\n" + sentences + "\n"})
    r = recall_for(tmp_path, [{"name": "f", "kind": "folder", "path": "f"}])
    try:
        r.sync()
        refs = [c["ref"] for c in r.open("f:terms.md", context=0)["chunks"]]
        assert len(refs) == len(set(refs)) > 2 and refs[1] == "f:terms.md#c2"
        hit = r.search("Clause77", mode="keyword")[0][0]
        assert "Clause77" in r.open(hit.ref, context=0)["text"]
    finally:
        r.close()
