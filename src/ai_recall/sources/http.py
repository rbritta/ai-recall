"""A live source over HTTP: any service that already searches its own data.

    [[sources]]
    name = "wiki"
    kind = "http"
    url = "http://127.0.0.1:8080/search"
    open_url = "http://127.0.0.1:8080/doc"     # optional: GET ?key=... gives one document
    headers = { Authorization = "Bearer ${WIKI_TOKEN}" }
    timeout = 10

ai-recall POSTs {"query": "...", "k": 20, "since": 1735689600, "until": null} and expects
{"results": [{"key": "...", "text": "...", "title": "...", "time": ..., "uri": "...", "score": 0.8}]},
best first. `key` and `text` are required. A source that is down is reported, and the search goes on
with the others.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

from ..config import ConfigError
from . import Document, LiveSource, parse_time


class HttpSource(LiveSource):
    kind = "http"

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if "url" not in config:
            raise ConfigError(f"source {name!r}: an http source needs `url`")
        self.url = config["url"]
        self.open_url = config.get("open_url")
        self.headers = {k: os.path.expandvars(str(v)) for k, v in (config.get("headers") or {}).items()}
        self.timeout = float(config.get("timeout", 10))

    def describe(self):
        return f"http {self.url}"

    def _call(self, url, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **self.headers})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    @staticmethod
    def _doc(item: dict) -> Document | None:
        if not isinstance(item, dict) or not item.get("key") or not item.get("text"):
            return None
        return Document(
            key=str(item["key"]),
            text=str(item["text"]),
            title=str(item.get("title") or ""),
            time=parse_time(item.get("time")),
            uri=str(item.get("uri") or ""),
            kind="record",
        )

    def search(self, query, k, since=None, until=None):
        body = self._call(self.url, {"query": query, "k": k, "since": since, "until": until})
        out = []
        for item in body.get("results") or []:
            doc = self._doc(item)
            if doc is not None:
                out.append((doc, float(item.get("score") or 0)))
        return out

    def open(self, key):
        if not self.open_url:
            return None
        sep = "&" if "?" in self.open_url else "?"
        return self._doc(self._call(f"{self.open_url}{sep}key={urllib.parse.quote(key)}"))
