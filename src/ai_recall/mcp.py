"""The MCP server: search, open and list_sources for any MCP client, over stdio.

    claude mcp add recall -- ai-recall serve --config /path/to/recall.toml

It speaks JSON-RPC 2.0, one message per line, with no dependency beyond the standard library. Nothing
it offers writes: indexing is `ai-recall sync`, run by you or a scheduler, never by the model.
"""

from __future__ import annotations

import json
import sys
import traceback

from . import __version__
from .engine import NotFound, Recall
from .search import breadcrumb

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = """\
Search everything this person keeps (notes, documents, transcripts, logs, chats) and cite where each \
fact came from. Start with `search`; read more around a hit with `open`. Quote the `ref` of every hit \
you rely on, and say so when nothing relevant came back instead of guessing. Search by meaning misses \
acronyms and codes and search by words misses paraphrases: when a search comes back thin, search again \
with synonyms, the expanded acronym, or the exact code."""

SEARCH_TOOL = {
    "name": "search",
    "title": "Search",
    "description": (
        "Search the indexed sources by words and by meaning at once. Returns the best passages, each with a "
        "`ref` to cite and to open. Use plain language or exact terms; put a phrase in double quotes to "
        "keep it together. Narrow with `sources` and a time window when you know them."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for."},
            "k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8, "description": "How many hits."},
            "sources": {"type": "array", "items": {"type": "string"}, "description": "Only these sources (see list_sources)."},
            "since": {
                "type": "string",
                "description": "Only documents from this time on, in local time like the dates in the results: 2026-12-01, 2026-12-01T10:00, or relative like 7d, 12h.",
            },
            "until": {
                "type": "string",
                "description": "Only documents before this time, in local time; a bare date includes that whole day.",
            },
            "mode": {
                "type": "string",
                "enum": ["hybrid", "keyword", "semantic"],
                "default": "hybrid",
                "description": "hybrid (the default) fuses words and meaning; the others are for checking one side.",
            },
        },
        "required": ["query"],
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}

OPEN_TOOL = {
    "name": "open",
    "title": "Open a ref",
    "description": (
        "Read the text behind a ref from `search`: the passage with the passages around it, or a whole "
        "document when the ref has no #fragment (e.g. notes:setup.md)."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "ref": {"type": "string", "description": "A ref as `search` returned it, e.g. notes:setup.md#L10-L24."},
            "context": {"type": "integer", "minimum": 0, "maximum": 10, "default": 1, "description": "Passages to add before and after."},
        },
        "required": ["ref"],
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}

SOURCES_TOOL = {
    "name": "list_sources",
    "title": "List sources",
    "description": "The sources that can be searched: name, kind, how many documents, and when each was last indexed.",
    "inputSchema": {"type": "object", "properties": {}},
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}

TOOLS = [SEARCH_TOOL, OPEN_TOOL, SOURCES_TOOL]

# Clients such as Claude Code hand the model the structured result, not the text: it carries what the model
# can use (the ref to cite and to open), never a path or an address on this machine.
LOCAL_ONLY = ("uri", "where")


def for_model(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in LOCAL_ONLY}


def format_hits(hits, warnings) -> str:
    if not hits:
        lines = ["No results."]
    else:
        lines = []
        for i, h in enumerate(hits, 1):
            where = breadcrumb(h.title, h.heading)
            when = f" ({h.to_dict()['time'][:10]})" if h.time else ""
            lines.append(f"{i}. [{h.ref}] {where}{when}\n   {h.snippet}")
    if warnings:
        lines.append("Warnings: " + "; ".join(warnings))
    return "\n".join(lines)


def format_open(doc: dict) -> str:
    head = f"[{doc['ref']}] {doc['title']}"
    if doc.get("time"):
        head += f" ({doc['time'][:10]})"
    parts = [head]
    for c in doc["chunks"] or []:
        label = " ".join(p for p in (c["location"], c["heading"]) if p)
        parts.append(f"--- {c['ref']}" + (f" ({label})" if label else ""))
        parts.append(c["text"])
    if not doc["chunks"]:
        parts.append(doc["text"])
    if doc.get("truncated"):
        parts.append("[more follows: open a later ref, or a ref with a #fragment]")
    return "\n".join(parts)


class Server:
    def __init__(self, recall_factory, out=None):
        self._factory = recall_factory
        self._recall: Recall | None = None
        self.out = out or sys.stdout.buffer
        self.protocol = PROTOCOLS[0]

    @property
    def recall(self) -> Recall:
        if self._recall is None:
            self._recall = self._factory()
        return self._recall

    def send(self, msg: dict) -> None:
        # "replace": a lone surrogate (half an emoji) in a result must not take the server down
        self.out.write(json.dumps(msg, ensure_ascii=False).encode("utf-8", "replace") + b"\n")
        self.out.flush()

    def handle(self, msg: dict) -> dict | None:
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:  # a notification: nothing to answer
            return None
        try:
            result = self.dispatch(method, msg.get("params") or {})
        except _RpcError as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": e.code, "message": str(e)}}
        except Exception as e:  # report, and keep serving
            traceback.print_exc(file=sys.stderr)
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"internal error: {e}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def dispatch(self, method: str, params: dict) -> dict:
        if method == "initialize":
            asked = params.get("protocolVersion")
            self.protocol = asked if asked in PROTOCOLS else PROTOCOLS[0]
            return {
                "protocolVersion": self.protocol,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "ai-recall", "title": "ai-recall", "version": __version__},
                "instructions": INSTRUCTIONS,
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            return self.call(params.get("name"), params.get("arguments") or {})
        raise _RpcError(-32601, f"method not found: {method}")

    def _structured(self) -> bool:
        return self.protocol >= "2025-06-18"

    def call(self, name: str, args: dict) -> dict:
        try:
            if name == "search":
                k = max(1, min(int(args.get("k", 8)), 50))
                hits, warnings = self.recall.search(
                    args.get("query", ""),
                    k=k,
                    mode=args.get("mode", "hybrid"),
                    sources=args.get("sources") or None,
                    since=args.get("since"),
                    until=args.get("until"),
                )
                result = {"content": [{"type": "text", "text": format_hits(hits, warnings)}]}
                if self._structured():
                    result["structuredContent"] = {"results": [for_model(h.to_dict(with_text=False)) for h in hits], "warnings": warnings}
                return result
            if name == "open":
                doc = self.recall.open(args.get("ref", ""), context=max(0, min(int(args.get("context", 1)), 10)))
                result = {"content": [{"type": "text", "text": format_open(doc)}]}
                if self._structured():
                    result["structuredContent"] = for_model(doc)
                return result
            if name == "list_sources":
                rows = self.recall.list_sources(removed=False)
                text = (
                    "\n".join(
                        f"- {r['name']} ({r['kind']}{', live' if r['live'] else ''}): {r['docs']} documents, {r['chunks']} passages"
                        + (f", last changed {r['last_indexed']}" if r["last_indexed"] else "")
                        for r in rows
                    )
                    or "No sources configured."
                )
                result = {"content": [{"type": "text", "text": text}]}
                if self._structured():
                    result["structuredContent"] = {"sources": [for_model(r) for r in rows]}
                return result
        except (ValueError, NotFound) as e:
            return {"content": [{"type": "text", "text": str(e)}], "isError": True}
        raise _RpcError(-32602, f"unknown tool: {name}")

    def serve(self, stream=None) -> None:
        stream = stream or sys.stdin.buffer
        for raw in stream:
            raw = raw.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                continue
            batch = msg if isinstance(msg, list) else [msg]
            replies = [r for r in (self.handle(m) for m in batch if isinstance(m, dict)) if r is not None]
            if isinstance(msg, list):
                if replies:
                    self.send(replies)
            elif replies:
                self.send(replies[0])


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
