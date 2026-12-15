"""Records: JSON Lines files and SQLite queries, one record per document, or windows of them.

    [[sources]]
    name = "tickets"
    kind = "jsonl"
    path = "exports/*.jsonl"         # a file or a glob
    id = "id"                        # a field; without it, the line number
    text = "{subject}\\n{body}"       # a field ("body"), a dotted path ("message.text") or a template
    title = "subject"
    time = "created_at"              # epoch seconds or milliseconds, or ISO 8601
    uri = "https://tickets.example.com/{id}"

    [[sources]]
    name = "messages"
    kind = "sqlite"
    path = "chat.db"
    query = "SELECT id, body AS text, sender AS title, sent_at AS time, chat FROM messages"

Chat-like records are too short to mean much one by one ("yes", "sent it"). A window joins consecutive
records of the same group into one document, the way a conversation reads:

    window = { group = "chat", gap = 1200, max_records = 15, max_chars = 1000 }

A window closes when the group changes, after `gap` seconds of silence, or when it is full. Each line
is "title: text", so the speaker stays in the text.
"""

from __future__ import annotations

import glob
import json
import re
import sqlite3
from pathlib import Path

from ..config import ConfigError, resolve_path
from . import Document, Source, fingerprint, parse_time

TEMPLATE = re.compile(r"\{([^{}]+)\}")
MAGIC = re.compile(r"[*?\[]")


def get_field(record: dict, path: str):
    value = record
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return None
    return value


def render(record: dict, spec: str | None) -> str:
    """A field, a dotted path, or a template with {field} parts. Missing parts render empty."""
    if not spec:
        return ""
    if "{" in spec:
        return TEMPLATE.sub(lambda m: _str(get_field(record, m.group(1).strip())), spec).replace("\\n", "\n").strip()
    return _str(get_field(record, spec)).strip()


def _str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


class RecordSource(Source):
    """Shared by jsonl and sqlite: field mapping, windows, and the scan/load cache."""

    defaults = {"text": "text", "id": "id", "title": "title", "time": "time", "uri": "uri"}

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        self.fields = {k: config.get(k, d) for k, d in self.defaults.items()}
        self.window = config.get("window")
        if self.window is not None and not isinstance(self.window, dict):
            raise ConfigError(f'source {name!r}: `window` is a table, e.g. {{ group = "chat", gap = 1200 }}')
        self.skipped = 0
        self._docs: dict[str, Document] = {}

    def records(self):
        """(key prefix, fallback key, record) for every record, in the source's order."""
        raise NotImplementedError

    def _document(self, key: str, rec: dict) -> Document | None:
        text = render(rec, self.fields["text"])
        if not text:
            return None
        return Document(
            key=key,
            text=text,
            title=render(rec, self.fields["title"]),
            time=parse_time(get_field(rec, self.fields["time"]) if self.fields["time"] else None),
            uri=render(rec, self.fields["uri"]),
            kind="record",
        )

    def _documents(self):
        singles = []
        for prefix, fallback, rec in self.records():
            rid = get_field(rec, self.fields["id"]) if self.fields["id"] else None
            key = prefix + (str(rid) if rid not in (None, "") else fallback)
            doc = self._document(key, rec)
            if doc is not None:
                singles.append((doc, rec))
        if not self.window:
            for doc, _ in singles:
                yield doc
            return
        yield from self._windows(singles)

    def _windows(self, singles):
        w = self.window
        group_field = w.get("group")
        gap = float(w.get("gap", 1200))
        max_records = int(w.get("max_records", 15))
        max_chars = int(w.get("max_chars", 1000))
        keyed = []
        for i, (doc, rec) in enumerate(singles):
            group = _str(get_field(rec, group_field)) if group_field else ""
            keyed.append((group, doc.time if doc.time is not None else float("-inf"), i, doc))
        keyed.sort(key=lambda t: (t[0], t[1], t[2]))
        run: list[tuple[str, Document]] = []

        def close():
            group = run[0][0]
            docs = [d for _, d in run]
            lines = [f"{d.title}: {d.text}" if d.title else d.text for d in docs]
            text = "\n".join(lines)
            times = [d.time for d in docs if d.time is not None]
            return Document(
                key=f"{group}@{docs[0].key}" if group else docs[0].key,
                text=text,
                title=group or docs[0].title,
                time=times[0] if times else None,
                uri=docs[0].uri,
                kind="record",
                fingerprint=fingerprint(text),
                meta={"records": len(docs), "first": docs[0].key, "last": docs[-1].key, "until": times[-1] if times else None},
            )

        size = 0
        for group, t, _, doc in keyed:
            if run:
                last = run[-1][1]
                silent = doc.time is not None and last.time is not None and doc.time - last.time > gap
                if group != run[0][0] or silent or len(run) >= max_records or size + len(doc.text) > max_chars:
                    yield close()
                    run, size = [], 0
            run.append((group, doc))
            size += len(doc.text) + len(doc.title) + 2
        if run:
            yield close()

    def scan(self):
        self.skipped = 0
        self._docs = {}
        for doc in self._documents():
            self._docs[doc.key] = doc
            yield doc.key, doc.fingerprint

    def load(self, key):
        return self._docs.get(key)


class JsonlSource(RecordSource):
    kind = "jsonl"

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if "path" not in config:
            raise ConfigError(f"source {name!r}: a jsonl source needs `path` (a file or a glob)")
        self.pattern = str(resolve_path(root, config["path"]))

    def describe(self):
        return f"jsonl {self.pattern}"

    def _files(self) -> list[tuple[str, Path]]:
        if not MAGIC.search(self.pattern):
            p = Path(self.pattern)
            return [(p.name, p)] if p.is_file() else []
        prefix = self.pattern[: MAGIC.search(self.pattern).start()]
        base = Path(prefix) if prefix.endswith(("/", "\\")) else Path(prefix).parent
        files = sorted(Path(f) for f in glob.glob(self.pattern, recursive=True) if Path(f).is_file())
        return [(f.relative_to(base).as_posix(), f) for f in files]

    def records(self):
        files = self._files()
        many = len(files) > 1
        for rel, path in files:
            with open(path, encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        self.skipped += 1
                        continue
                    if not isinstance(rec, dict):
                        self.skipped += 1
                        continue
                    # ids are only unique within a file, so with several files the key starts with it
                    yield (f"{rel}:" if many else ""), f"L{n}", rec


class SqliteSource(RecordSource):
    kind = "sqlite"

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if "path" not in config or "query" not in config:
            raise ConfigError(f"source {name!r}: a sqlite source needs `path` and `query`")
        self.path = resolve_path(root, config["path"])
        self.query = config["query"]

    def describe(self):
        return f"sqlite {self.path}"

    def records(self):
        if not self.path.is_file():
            raise ConfigError(f"source {self.name!r}: no database at {self.path}")
        db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            for n, row in enumerate(db.execute(self.query), 1):
                yield "", f"row{n}", dict(row)
        finally:
            db.close()
