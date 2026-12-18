"""The MCP server: search, open and list_sources for any MCP client, over stdio.

    claude mcp add recall -- ai-recall serve --config /path/to/recall.toml

It speaks JSON-RPC 2.0, one message per line, with no dependency beyond the standard library. Nothing
it offers writes: indexing is `ai-recall sync`, run by you or a scheduler, never by the model.
"""

from __future__ import annotations

import ipaddress
import json
import math
import sys
import traceback
from urllib.parse import urlsplit, urlunsplit

from . import __version__
from .config import ConfigError
from .embedders import EmbedderError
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
        "keep it together. Narrow with `sources` and a time window when you know them. Each hit carries "
        "`ranks` (its place in each list that found it) and `scores` (that list's own score: cosine similarity "
        "for meaning, BM25 for words): a hit found by one list only, with a low score, is a loose match."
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
# can use (the ref to cite and to open, a web link), never a path or an address on this machine. Warnings
# and errors say what happened in general words; the details go to the server's stderr.
EMBEDDER_DOWN = "search by meaning is unavailable right now (the embedder did not answer); search with mode hybrid or keyword"


def for_model(d: dict) -> dict:
    # `why` stays a field for programs (the HTTP server, --json): what the tools answer is what the agent
    # eval recorded, and a new field there means recording it again
    out = {k: v for k, v in d.items() if k not in ("where", "why")}
    link = _web_link(str(out.get("uri") or ""))
    if link:
        out["uri"] = link
    else:
        out.pop("uri", None)
    return out


LOCAL_NAMES = (".local", ".lan", ".internal", ".home.arpa", ".localdomain")


def _web_link(uri: str) -> str | None:
    """The link as the model may see it: http(s) to a host outside this machine and its network, without a
    user or password in it. Anything else is None."""
    try:
        parts = urlsplit(uri)
        host = (parts.hostname or "").rstrip(".").lower()
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_reserved or ip.is_multicast:
            return None
    elif host == "localhost" or "." not in host or host.endswith(LOCAL_NAMES):
        return None  # "intranet", "nas.lan": names that only mean something here
    netloc = (f"[{host}]" if ip is not None and ip.version == 6 else host) + (f":{port}" if port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _int(value, name: str, low: int, high: int, default: int) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"`{name}` must be an integer")
    try:
        n = float(value)
    except ValueError:
        raise ValueError(f"`{name}` must be an integer, not {value!r}") from None
    if not math.isfinite(n) or n != int(n):
        raise ValueError(f"`{name}` must be an integer, not {value!r}")
    return max(low, min(int(n), high))


def _text(value, name: str, required: bool = False) -> str | None:
    if value is None or value == "":
        if required:
            raise ValueError(f"`{name}` is required")
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"`{name}` must be a string")
    return str(value)


def _names(value) -> list[str] | None:
    if value is None or value == [] or value == "":
        return None
    if isinstance(value, str):
        return [value]  # a model that means one source sometimes sends it bare
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("`sources` must be a list of source names (see list_sources)")
    return value


def format_hits(hits, warnings) -> str:
    if not hits:
        lines = ["No results."]
    else:
        lines = []
        for i, h in enumerate(hits, 1):
            where = breadcrumb(h.title, h.heading)
            when = f" ({h.to_dict()['time'][:10]})" if h.time else ""
            lines.append(f"{i}. [{h.ref}] {where}{when}\n   {h.snippet}")
            if h.also:
                lines.append(f"   (the same lines are also in {', '.join(h.also)})")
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
    if doc.get("next"):
        parts.append(f"[more follows: open {doc['next']}]")
    elif doc.get("truncated"):
        parts.append("[cut here: the passage is longer than one answer]")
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
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "error": {"code": -32603, "message": f"internal error ({type(e).__name__}); the details are in the server's log"},
            }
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
        if not isinstance(args, dict):
            return {"content": [{"type": "text", "text": "the arguments must be an object"}], "isError": True}
        try:
            if name == "search":
                hits, warnings = self.recall.search(
                    _text(args.get("query"), "query", required=True),
                    k=_int(args.get("k"), "k", 1, 50, 8),
                    mode=_text(args.get("mode"), "mode") or "hybrid",
                    sources=_names(args.get("sources")),
                    since=_text(args.get("since"), "since"),
                    until=_text(args.get("until"), "until"),
                )
                result = {"content": [{"type": "text", "text": format_hits(hits, warnings)}]}
                if self._structured():
                    result["structuredContent"] = {"results": [for_model(h.to_dict(with_text=False)) for h in hits], "warnings": warnings}
                return result
            if name == "open":
                doc = self.recall.open(_text(args.get("ref"), "ref", required=True), context=_int(args.get("context"), "context", 0, 10, 1))
                result = {"content": [{"type": "text", "text": format_open(doc)}]}
                if self._structured():
                    structured = for_model(doc)
                    if structured["chunks"]:
                        del structured["text"]  # the same text is in the chunks: once is enough
                    result["structuredContent"] = structured
                return result
            if name == "list_sources":
                rows = self.recall.list_sources(removed=False)
                text = (
                    "\n".join(
                        f"- {r['name']} ({r['kind']}{', live' if r['live'] else ''}): {r['docs']} documents, {r['chunks']} passages"
                        + (f" ({r['without_vector']} without a vector yet: found by words only)" if r["without_vector"] else "")
                        + (f", last changed {r['last_indexed']}" if r["last_indexed"] else "")
                        + ("" if r["live"] or r["last_indexed"] else ", never indexed")
                        for r in rows
                    )
                    or "No sources configured."
                )
                result = {"content": [{"type": "text", "text": text}]}
                if self._structured():
                    result["structuredContent"] = {"sources": [for_model(r) for r in rows]}
                return result
        except (ValueError, NotFound, ConfigError) as e:
            return {"content": [{"type": "text", "text": str(e)}], "isError": True}
        except EmbedderError as e:
            print(f"ai-recall: embedder: {e}", file=sys.stderr)
            return {"content": [{"type": "text", "text": EMBEDDER_DOWN}], "isError": True}
        raise _RpcError(-32602, f"unknown tool: {name}")

    def serve(self, stream=None) -> None:
        stream = stream or sys.stdin.buffer
        # stdout carries the protocol and nothing else: a plugin's print() goes to stderr while serving
        real, sys.stdout = sys.stdout, sys.stderr
        try:
            self._serve(stream)
        finally:
            sys.stdout = real

    def _serve(self, stream) -> None:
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
