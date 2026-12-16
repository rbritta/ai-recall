"""What a sync that runs for days must get right: a file it cannot read now, a folder that comes back empty,
an age limit that moves, and settings written the short way."""

import json
import os
import sys
import time

import pytest

from ai_recall import Recall, parse_config
from ai_recall.chunking import first_heading
from ai_recall.sources.records import render

from .conftest import write


def recall_for(tmp_path, sources):
    return Recall(parse_config({"index": "i.db", "sources": sources}, tmp_path), log=lambda m: None)


def keys(r, source):
    return sorted(r.store.fingerprints(source))


def test_patterns_written_as_one_string_are_one_pattern(tmp_path):
    write(tmp_path / "notes", {"top.md": "# Top\n\ntop\n", "sub/deep.md": "# Deep\n\ndeep\n", "secret.env": "KEY=1\n"})
    r = recall_for(tmp_path, [{"name": "n", "kind": "folder", "path": "notes", "include": "**/*.md", "exclude": "sub/**"}])
    try:
        r.sync()
        assert keys(r, "n") == ["top.md"]
        assert r.search("top", sources="n", mode="keyword")[0]  # a source name, not its letters
    finally:
        r.close()


@pytest.mark.skipif(sys.platform != "win32", reason="a file another process holds locked is a Windows thing")
def test_a_file_locked_by_another_process_keeps_what_was_indexed(tmp_path):
    import msvcrt

    write(tmp_path / "logs", {"app.log": "service started on port 8080\n"})
    r = recall_for(tmp_path, [{"name": "logs", "kind": "folder", "path": "logs", "include": ["*.log"]}])
    try:
        r.sync()
        p = tmp_path / "logs" / "app.log"
        with open(p, "r+b") as fh:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1 << 20)
            os.utime(p, (time.time() + 5,) * 2)
            rep = r.sync()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1 << 20)
        assert rep.removed == 0 and rep.errors and "could not read app.log" in rep.errors[0]
        assert r.search("8080", mode="keyword")[0]
    finally:
        r.close()


def test_a_read_error_keeps_what_was_indexed(tmp_path, monkeypatch):
    write(tmp_path / "notes", {"a.md": "# A\n\nthe port is 8080\n"})
    r = recall_for(tmp_path, [{"name": "n", "kind": "folder", "path": "notes"}])
    try:
        r.sync()
        os.utime(tmp_path / "notes" / "a.md", (time.time() + 5,) * 2)
        src = r.sources["n"]

        def refuse(key):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(src, "load", refuse)
        rep = r.sync()
        assert rep.removed == 0 and "could not read a.md (Permission denied)" in rep.errors[0]
        assert r.search("8080", mode="keyword")[0]
    finally:
        r.close()


def test_a_source_that_comes_back_empty_keeps_its_documents_until_prune(tmp_path):
    write(tmp_path / "share", {"a.md": "# A\n\nalpha\n", "b.md": "# B\n\nbeta\n"})
    r = recall_for(tmp_path, [{"name": "s", "kind": "folder", "path": "share"}])
    try:
        r.sync()
        for f in ("a.md", "b.md"):
            (tmp_path / "share" / f).unlink()
        rep = r.sync()
        assert rep.removed == 0 and "found nothing, so its 2 documents stay" in rep.errors[0]
        assert r.sync(prune=True).removed == 2
    finally:
        r.close()


def test_one_file_gone_of_many_still_leaves(tmp_path):
    write(tmp_path / "share", {"a.md": "# A\n\nalpha\n", "b.md": "# B\n\nbeta\n"})
    r = recall_for(tmp_path, [{"name": "s", "kind": "folder", "path": "share"}])
    try:
        r.sync()
        (tmp_path / "share" / "a.md").unlink()
        rep = r.sync()
        assert rep.removed == 1 and not rep.errors
    finally:
        r.close()


def test_the_age_limit_moves_with_the_clock_in_a_long_running_sync(tmp_path, monkeypatch):
    write(tmp_path / "logs", {"2026-12-14.log": "deploy finished\n"})
    two_days_ago = time.time() - 2 * 86400
    os.utime(tmp_path / "logs" / "2026-12-14.log", (two_days_ago, two_days_ago))
    r = recall_for(tmp_path, [{"name": "logs", "kind": "folder", "path": "logs", "include": ["*.log"], "max_age_days": 3}])
    try:
        assert r.sync().added == 1
        later = time.time() + 5 * 86400
        monkeypatch.setattr(time, "time", lambda: later)
        rep = r.sync()
        assert rep.removed == 1 and not rep.errors  # too old is gone, not a folder that came back empty
    finally:
        r.close()


def test_a_template_keeps_backslashes_that_are_in_the_record():
    rec = {"subject": "Build fails", "body": "Path is share\\new\\tools, regex a\\nb"}
    assert render(rec, "{subject}\\n{body}") == "Build fails\nPath is share\\new\\tools, regex a\\nb"
    assert render(rec, "{subject}\n{body}") == "Build fails\nPath is share\\new\\tools, regex a\\nb"


def test_a_chat_window_stays_in_its_file(tmp_path):
    for channel, user, text in [("platform", "Ana", "code freeze tomorrow"), ("incidents", "Bruno", "GW-1042 going up")]:
        folder = tmp_path / "export" / channel
        folder.mkdir(parents=True)
        (folder / "2025-12-08.json").write_text(json.dumps([{"user": user, "text": text, "ts": "1765180800"}]))
    r = recall_for(
        tmp_path,
        [{"name": "slack", "kind": "jsonl", "path": "export/*/*.json", "title": "user", "time": "ts", "window": {"gap": 1800}}],
    )
    try:
        r.sync()
        texts = sorted(r.open(f"slack:{k}")["text"] for k in keys(r, "slack"))
        assert texts == ["Ana: code freeze tomorrow", "Bruno: GW-1042 going up"]
    finally:
        r.close()


def test_a_jsonl_file_that_is_not_there_is_an_error(tmp_path):
    r = recall_for(tmp_path, [{"name": "t", "kind": "jsonl", "path": "tickets.jsonl"}])
    try:
        rep = r.sync()
        assert rep.errors and "no file at" in rep.errors[0]
    finally:
        r.close()


def test_a_title_ending_in_a_sharp_keeps_it():
    assert first_heading("# Notes on C#\n") == "Notes on C#"
    assert first_heading("# Closed ##\n") == "Closed"


def test_sync_every_reports_a_bad_round_and_goes_on(tmp_path, monkeypatch, capsys):
    """The loop of `sync --every`: a round that raises is reported, and the next one runs."""
    import types

    from ai_recall import cli
    from ai_recall.engine import Recall as Engine

    write(tmp_path, {"notes/a.md": "# A\n\nalpha\n"})
    (tmp_path / "recall.toml").write_text('[[sources]]\nname = "notes"\nkind = "folder"\npath = "notes"\n')
    real, rounds, naps = Engine.sync, [], []

    def sync(self, **kw):
        rounds.append(kw)
        if len(rounds) == 1:
            raise RuntimeError("the disk went away")
        return real(self, **kw)

    def sleep(seconds):
        naps.append(seconds)
        if len(naps) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(Engine, "sync", sync)
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(sleep=sleep))
    assert cli.main(["--config", str(tmp_path / "recall.toml"), "sync", "--every", "5"]) == 0, "Ctrl-C ends the loop cleanly"
    out = capsys.readouterr()
    assert "error: RuntimeError: the disk went away" in out.err
    assert "1 added" in out.out, "the round after the error ran"
    assert naps == [5, 5, 5] and all(kw["wait"] == 0 for kw in rounds), "a looping sync never waits on the lock"
    assert out.out.count("added") == 1, "a round with nothing new prints nothing"
