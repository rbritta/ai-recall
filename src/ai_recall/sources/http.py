"""A live source over HTTP: any service that already searches its own data.

    [[sources]]
    name = "wiki"
    kind = "http"
    url = "http://127.0.0.1:8080/search"
    open_url = "http://127.0.0.1:8080/doc"     # optional: GET ?key=... gives one document
    headers = { Authorization = "Bearer ${WIKI_TOKEN}" }
    timeout = 10

ai-recall POSTs {"query": "...", "k": 20, "since": 1735689600, "until": null} (epoch seconds, or null)
and expects {"results": [{"key": "...", "text": "...", "title": "...", "time": ..., "uri": "...",
"score": 0.8}]}, best first. `key` and `text` are required; `time` is epoch seconds or ISO 8601. A source
that is down, slow past `timeout` (the whole call, not each read) or answers something else is a warning,
and the search goes on with the others. docs/SOURCES.md has the details.
"""

from __future__ import annotations

import os
import urllib.parse

from ..config import ConfigError
from ..embedders import UNSET_VAR
from ..net import HttpError, fetch_json
from . import Document, LiveSource


def expand(name: str, what: str, value) -> str:
    """$VARS expanded; one that is not set is a configuration error, not a literal "${TOKEN}" sent along."""
    out = os.path.expandvars(str(value))
    unset = UNSET_VAR.search(out)
    if unset:
        raise ConfigError(f"source {name!r}: {what} uses {unset.group(0)}, which is not set")
    return out


class HttpSource(LiveSource):
    kind = "http"

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if "url" not in config:
            raise ConfigError(f"source {name!r}: an http source needs `url`")
        self.url = expand(name, "`url`", config["url"])
        self.open_url = expand(name, "`open_url`", config["open_url"]) if config.get("open_url") else None
        self.headers = {k: expand(name, f"header {k}", v) for k, v in (config.get("headers") or {}).items()}
        self.timeout = float(config.get("timeout", 10))
        self.max_bytes = int(config.get("max_bytes", 20_000_000))

    def describe(self):
        return f"http {self.url}"

    def _call(self, url, payload=None):
        return fetch_json(url, payload, self.headers, self.timeout, self.max_bytes)

    @staticmethod
    def _doc(item) -> Document | None:
        if not isinstance(item, dict) or not item.get("key") or not item.get("text"):
            return None
        return Document(
            key=str(item["key"]),
            text=str(item["text"]),
            title=str(item.get("title") or ""),
            time=item.get("time"),
            uri=str(item.get("uri") or ""),
            kind="record",
        )

    def search(self, query, k, since=None, until=None):
        body = self._call(self.url, {"query": query, "k": k, "since": since, "until": until})
        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list):
            raise HttpError('the answer has no "results" list')
        out = []
        for item in results:
            doc = self._doc(item)
            # a bad score is left for the engine to count; a result without key or text is not a result
            out.append((doc, item.get("score") or 0) if doc is not None else (None, None))
        return out

    def open(self, key):
        if not self.open_url:
            return None
        sep = "&" if "?" in self.open_url else "?"
        try:
            return self._doc(self._call(f"{self.open_url}{sep}key={urllib.parse.quote(key)}"))
        except HttpError as e:
            if e.status == 404:
                return None
            raise
