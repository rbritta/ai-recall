"""Shared test helpers. No test calls a model: meaning is faked by a tiny concept embedder."""

from __future__ import annotations

import json
import re
import textwrap
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from ai_recall import Recall, parse_config
from ai_recall.embedders import Embedder

# words in one set mean the same thing to the fake embedder; every other word gets a weak hashed bucket
CONCEPTS = [
    {"car", "vehicle", "automobile", "truck", "cars"},
    {"tax", "levy", "duty", "taxes"},
    {"doctor", "physician", "clinic", "appointment", "dentist"},
    {"rain", "storm", "weather", "drizzle", "raining"},
    {"money", "payment", "transfer", "wire", "pay", "paid"},
    {"password", "passwords", "credential", "credentials", "secret", "keys", "key"},
    {"rotate", "change", "renew", "renewed", "replace", "rotation", "changed"},
    {"dog", "puppy", "pet", "vet", "veterinarian"},
]
BUCKETS = 24
WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder(Embedder):
    kind = "fake"

    def __init__(self, config=None):
        super().__init__(config or {"model": "concepts-v1"})
        self.calls = 0

    def _embed(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            v = np.zeros(len(CONCEPTS) + BUCKETS, dtype=np.float32)
            for w in WORD.findall(t.lower()):
                for i, c in enumerate(CONCEPTS):
                    if w in c:
                        v[i] += 1.0
                        break
                else:
                    v[len(CONCEPTS) + zlib.crc32(w.encode()) % BUCKETS] += 0.15
            out.append(v)
        return out


def write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


CORPUS = {
    "security.md": """
        # Security

        ## Keys

        We rotate the API credentials every 90 days.
        The owner of the vault is the platform team.

        ## Errors

        Error E4012 means the token expired; ask for a new one.
    """,
    "garage.md": """
        # Garage

        The automobile goes to the mechanic every spring.
        Annual levy on the vehicle is due in March.
    """,
    "pets.md": """
        # Pets

        The puppy sees the veterinarian on Fridays.
    """,
    "notes/weather.txt": """
        Drizzle all week, the storm comes on Sunday.
    """,
}


@pytest.fixture(autouse=True)
def close_what_was_opened(monkeypatch):
    """Every Recall a test makes is closed after it, even when the test fails halfway."""
    made, init = [], Recall.__init__

    def tracking(self, *args, **kw):
        init(self, *args, **kw)
        made.append(self)

    monkeypatch.setattr(Recall, "__init__", tracking)
    yield
    for r in made:
        r.close()


def make_recall(tmp_path: Path, sources: list[dict], embedder=True, files=None, search=None) -> Recall:
    write(tmp_path / "data", files if files is not None else CORPUS)
    config = parse_config({"index": "index.db", "sources": sources, "search": search or {}}, tmp_path)
    r = Recall(config, log=lambda m: None)
    if embedder:
        r.embedder = FakeEmbedder()
    return r


@pytest.fixture
def recall(tmp_path):
    r = make_recall(tmp_path, [{"name": "docs", "kind": "folder", "path": "data", "include": ["**/*.md", "**/*.txt"]}])
    r.sync()
    yield r
    r.close()


class StubServer:
    """A local HTTP server answering with a function of the request body."""

    def __init__(self, answer):
        outer = self
        self.requests = []

        class H(BaseHTTPRequestHandler):
            def _reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body, dict(self.headers)))
                self._reply(answer(self.path, body))

            def do_GET(self):
                outer.requests.append((self.path, None, dict(self.headers)))
                self._reply(answer(self.path, None))

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def stub():
    servers = []

    def start(answer):
        s = StubServer(answer)
        servers.append(s)
        return s

    yield start
    for s in servers:
        s.close()
