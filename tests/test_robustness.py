"""What a bad record, a bad answer or a stale configuration must not do: crash, hang, leak or serve the wrong text."""

import io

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
