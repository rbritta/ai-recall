"""The same searches as JSON over HTTP, for a program that does not speak MCP: one index, or many.

    ai-recall serve --http 8493                                   # the one config `search` would use
    ai-recall serve --http 8493 --allow "~/teams/*/recall.toml" --sync --every 600

With --allow, each request names its index by its config ("config": a path matching one of the patterns),
and an index is opened on its first request; without it there is one index and "config" can be left out.

    POST /search   {"query", "k", "mode", "sources", "since", "until", "text", "scope"}  -> {"results", "warnings"}
    POST /open     {"ref", "context"}                                         -> as `ai-recall open --json`
    POST /sources  {}                                                         -> {"sources", "last_sync"}
    POST /sync     {}  (only with --sync)                                     -> the report, as `sync --json`
    POST /teach    {"query", "ref", "event", "scope"}  (only with --teach)    -> as `ai-recall teach --json`
    GET  /health                                                              -> {"ok", "version", "indexes"}

A result carries its full text unless the request says "text": false. A search never waits for a sync: the
sync writes through its own connection while searches read. Syncs run one at a time across every index
(embedding is the slow part, and it shares one machine), and a request for a sync that is already running
waits for that one and gets its report. With --every, every index the patterns match is synced on a timer.

It listens on 127.0.0.1 unless told otherwise, and has no authentication: anyone who can reach the port
can read every index it serves.
"""

from __future__ import annotations

import glob
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config
from .embedders import EmbedderError
from .engine import NotFound, Recall
from .search import MODES
from .store import Busy

MAX_BODY = 1 << 20
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _key(path) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve()))


class Index:
    """One index the server serves: a Recall for searches (one at a time on its connection), reopened when
    the config file changes, and the report of its last sync."""

    def __init__(self, config: Path, opener):
        self.config = config
        self.opener = opener
        self.lock = threading.Lock()
        self.sync_lock = threading.Lock()
        self.recall = None
        self.mtime = None
        self.searches = 0
        self.last_sync = None

    def open(self) -> Recall:
        mtime = self.config.stat().st_mtime
        if self.recall is None or mtime != self.mtime:
            fresh = self.opener(self.config)
            if self.recall is not None:
                self.recall.close()
            self.recall, self.mtime = fresh, mtime
        return self.recall

    def close(self):
        with self.lock:
            if self.recall is not None:
                self.recall.close()
                self.recall = None


class Service:
    """What the handler calls: the indexes, the gate that keeps syncs one at a time, the timer."""

    def __init__(self, single: Path | None = None, allow=(), sync: bool = False, opener=None, log=None, teach: bool = False):
        self.single = Path(single) if single else None
        self.allow = list(allow or [])
        self.sync_allowed = sync
        self.teach_allowed = teach
        self.opener = opener or (lambda path: Recall(load_config(path), log=self.log))
        self.log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.indexes: dict[str, Index] = {}
        self.lock = threading.Lock()
        self.sync_gate = threading.Lock()
        self.stopped = threading.Event()

    def configs(self) -> list[Path]:
        """Every config this server may serve: the one it was started with, or what the patterns match now."""
        if self.single is not None:
            return [self.single]
        found = {}
        for pattern in self.allow:
            for p in glob.glob(os.path.expanduser(pattern), recursive=True):
                if os.path.isfile(p):
                    found.setdefault(_key(p), Path(p).resolve())
        return [found[k] for k in sorted(found)]

    def index(self, given) -> Index:
        if self.single is not None:
            if given and _key(given) != _key(self.single):
                raise NotFound("this server serves one index; leave out config or name that one")
            path = self.single
        else:
            if not given or not isinstance(given, str):
                raise ValueError("config: the path of the index's recall.toml is required")
            wanted = _key(given)
            path = next((p for p in self.configs() if _key(p) == wanted), None)
            if path is None:
                raise NotFound("no such config among the ones this server may serve")
        with self.lock:
            key = _key(path)
            if key not in self.indexes:
                self.indexes[key] = Index(path, self.opener)
            return self.indexes[key]

    # the calls ------------------------------------------------------------------------------------

    def search(self, body: dict) -> dict:
        ix = self.index(body.get("config"))
        query = body.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query: the text to look for is required")
        k = _int(body.get("k"), "k", 1, 100, 8)
        mode = body.get("mode") or "hybrid"
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        sources = body.get("sources")
        if sources is not None and not (isinstance(sources, list) and all(isinstance(s, str) for s in sources)):
            raise ValueError("sources: a list of source names")
        scope = _text(body, "scope")
        with ix.lock:
            hits, warnings = ix.open().search(
                query[:4000], k=k, mode=mode, sources=sources, since=_opt(body, "since"), until=_opt(body, "until"), scope=scope
            )
            ix.searches += 1
        text = body.get("text", True) is not False
        return {"results": [h.to_dict(with_text=text) for h in hits], "warnings": warnings}

    def open(self, body: dict) -> dict:
        ix = self.index(body.get("config"))
        ref = body.get("ref")
        if not isinstance(ref, str) or not ref:
            raise ValueError("ref: a ref as search returned it is required")
        with ix.lock:
            return ix.open().open(ref, context=_int(body.get("context"), "context", 0, 10, 1))

    def sources(self, body: dict) -> dict:
        ix = self.index(body.get("config"))
        with ix.lock:
            rows = ix.open().list_sources()
        return {"sources": rows, "last_sync": ix.last_sync}

    def teach(self, body: dict) -> dict:
        if not self.teach_allowed:
            raise PermissionError("teaching over HTTP is off (start the server with --teach)")
        ix = self.index(body.get("config"))
        query, ref = body.get("query"), body.get("ref")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query: the words as the person searched them are required")
        if not isinstance(ref, str) or not ref:
            raise ValueError("ref: the document, as search names it (source:key), is required")
        with ix.lock:
            return ix.open().teach(query[:4000], ref, event=_text(body, "event") or "chosen", scope=_text(body, "scope"))

    def sync(self, body: dict) -> dict:
        if not self.sync_allowed:
            raise PermissionError("sync over HTTP is off (start the server with --sync)")
        return self.sync_index(self.index(body.get("config")))

    def sync_index(self, ix: Index) -> dict:
        """One sync of one index, through a Recall of its own. A sync of it already running is waited for,
        and its report is the answer: two in a row would read the same sources twice."""
        if not ix.sync_lock.acquire(blocking=False):
            with ix.sync_lock:
                return dict(ix.last_sync or {}, shared=True)
        try:
            with self.sync_gate:
                r = self.opener(ix.config)
                try:
                    report = r.sync().to_dict()
                finally:
                    r.close()
            report["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            ix.last_sync = report
            if report["errors"]:
                self.log(f"sync {ix.config}: {'; '.join(report['errors'])}")
            return report
        finally:
            ix.sync_lock.release()

    def health(self) -> dict:
        with self.lock:
            indexes = {
                str(ix.config): {
                    "searches": ix.searches,
                    "last_sync": {k: v for k, v in (ix.last_sync or {}).items() if k in ("at", "ok", "errors")},
                }
                for ix in self.indexes.values()
            }
        return {"ok": True, "version": __version__, "indexes": indexes}

    def every(self, seconds: float) -> None:
        """Sync every index the server may serve, every `seconds`, until stopped. One that fails is logged
        and the others go on."""
        while not self.stopped.wait(seconds):
            for path in self.configs():
                if self.stopped.is_set():
                    return
                try:
                    self.sync_index(self.index(str(path)))
                except Exception as e:  # one index that cannot sync does not stop the others
                    self.log(f"sync {path}: {type(e).__name__}: {e}")

    def close(self):
        self.stopped.set()
        with self.lock:
            for ix in self.indexes.values():
                ix.close()


def _int(value, name, low, high, default) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name}: a whole number from {low} to {high}")
    return value


def _text(body, name):
    value = body.get(name)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name}: text")
    return value or None


def _opt(body, name):
    value = body.get(name)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name}: a time as text, e.g. 2026-12-01 or 7d")
    return value or None


ROUTES = {"/search": "search", "/open": "open", "/sources": "sources", "/sync": "sync", "/teach": "teach"}


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"ai-recall/{__version__}"

        def log_message(self, *args):
            pass

        def _reply(self, status: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split("?")[0] == "/health":
                return self._reply(200, service.health())
            self._reply(404, {"error": f"no such route: GET {self.path}"})

        def do_POST(self):
            name = ROUTES.get(self.path.split("?")[0])
            if name is None:
                return self._reply(404, {"error": f"no such route: POST {self.path}"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if not 0 <= size <= MAX_BODY:
                return self._reply(400, {"error": f"the body must be JSON of at most {MAX_BODY} bytes"})
            try:
                body = json.loads(self.rfile.read(size).decode("utf-8") or "{}") if size else {}
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, UnicodeDecodeError):
                return self._reply(400, {"error": "the body must be a JSON object"})
            try:
                return self._reply(200, getattr(service, name)(body))
            except PermissionError as e:
                return self._reply(403, {"error": str(e)})
            except Busy as e:  # the taught log held by a stuck writer: try again later
                return self._reply(503, {"error": str(e)})
            except (NotFound, FileNotFoundError) as e:
                return self._reply(404, {"error": str(e)})
            except (ValueError, ConfigError, EmbedderError) as e:
                return self._reply(400, {"error": str(e)})
            except sqlite3.DatabaseError as e:
                return self._reply(500, {"error": f"the index cannot be read ({e})"})
            except Exception as e:  # the server stays up; the details go to the log
                service.log(f"{self.path}: {type(e).__name__}: {e}")
                return self._reply(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def parse_address(value: str) -> tuple[str, int]:
    host, sep, port = str(value).rpartition(":")
    host = host.strip("[]") if sep else "127.0.0.1"
    try:
        number = int(port)
    except ValueError:
        number = -1
    if not 0 <= number <= 65535:
        raise ValueError(f"--http: [HOST:]PORT, e.g. 8493 or 127.0.0.1:8493; not {value!r}")
    return host or "127.0.0.1", number


def make_server(service: Service, host: str = "127.0.0.1", port: int = 0) -> _Server:
    return _Server((host, port), make_handler(service))


def serve_http(args) -> int:
    host, port = parse_address(args.http)
    if args.every is not None and args.every <= 0:
        raise ValueError("--every: seconds, more than 0")
    if args.allow:
        service = Service(allow=args.allow, sync=args.sync, teach=args.teach)
        if not service.configs():
            print("ai-recall: no recall.toml matches --allow yet; serving them as they appear", file=sys.stderr)
    else:
        cfg = load_config(args.config)  # fail now, with the reason, not on the first request
        service = Service(single=cfg.path, sync=args.sync, teach=args.teach)
        service.index(None).open()
    if host not in LOOPBACK:
        print(f"ai-recall: listening on {host} with no authentication: anyone who reaches it reads the index", file=sys.stderr)
    server = make_server(service, host, port)
    if args.every:
        threading.Thread(target=service.every, args=(args.every,), daemon=True, name="ai-recall-every").start()
    print(f"ai-recall: serving on http://{host}:{server.server_address[1]}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()
    return 0
