"""Records: JSON Lines files and SQLite queries, one record per document, or windows of them.

    [[sources]]
    name = "tickets"
    kind = "jsonl"
    path = "exports/*.jsonl"         # a file or a glob; a .json file holding an array works too
    id = "id"                        # a field; without it, the line number
    text = "{subject}\\n{body}"       # a field ("body"), a dotted path ("message.text") or a template
    title = "subject"
    time = "created_at"              # epoch seconds or milliseconds, or ISO 8601
    uri = "https://tickets.example.com/{id}"
    aliases = "nicknames"            # optional: a list, or text with "|" between, a query finds it by exactly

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

A key is the `id` field, or the line (L12) or position (r12) without one. With a glob, every key starts
with its file (`2026-12.jsonl:7`), so the keys of one file do not change when another file arrives. Two
records with the same key are both kept, the second as `7~2`, and the sync report says so, as it says how
many lines were not JSON objects.
"""

from __future__ import annotations

import glob
import json
import re
import sqlite3
from pathlib import Path

from ..config import ConfigError, resolve_path
from . import Document, Source, as_aliases, fingerprint, parse_time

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
        # a "\n" written in the template is a line break; one inside a field's value is the field's own text
        return TEMPLATE.sub(lambda m: _str(get_field(record, m.group(1).strip())), spec.replace("\\n", "\n")).strip()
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
        self.aliases = config.get("aliases")
        self.window = config.get("window")
        if self.window is not None and not isinstance(self.window, dict):
            raise ConfigError(f'source {name!r}: `window` is a table, e.g. {{ group = "chat", gap = 1200 }}')
        self.skipped = 0
        self.repeated = 0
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
            aliases=as_aliases(get_field(rec, self.aliases)) if self.aliases and not self.window else [],
        )

    def _documents(self):
        singles = []
        for prefix, fallback, rec in self.records():
            rid = get_field(rec, self.fields["id"]) if self.fields["id"] else None
            key = prefix + (str(rid) if rid not in (None, "") else fallback)
            doc = self._document(key, rec)
            if doc is not None:
                singles.append((doc, rec, prefix))
        if not self.window:
            for doc, _, _ in singles:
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
        for i, (doc, rec, prefix) in enumerate(singles):
            group = _str(get_field(rec, group_field)) if group_field else ""
            # a window stays in its file: in an export with a folder per channel, the file is the channel
            keyed.append((prefix, group, doc.time if doc.time is not None else float("-inf"), i, doc))
        keyed.sort(key=lambda t: t[:4])
        run: list[tuple[str, Document]] = []
        run_of = None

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
        for prefix, group, _, _, doc in keyed:
            if run:
                last = run[-1][1]
                silent = doc.time is not None and last.time is not None and doc.time - last.time > gap
                if (prefix, group) != run_of or silent or len(run) >= max_records or size + len(doc.text) > max_chars:
                    yield close()
                    run, size = [], 0
            if not run:
                run_of = (prefix, group)
            run.append((group, doc))
            size += len(doc.text) + len(doc.title) + 2
        if run:
            yield close()

    def scan(self):
        self.skipped = self.repeated = 0
        self._docs = {}
        seen: dict[str, int] = {}
        for doc in self._documents():
            if doc.key in seen:
                self.repeated += 1
                seen[doc.key] += 1
                doc.key = f"{doc.key}~{seen[doc.key]}"
            seen.setdefault(doc.key, 1)
            self._docs[doc.key] = doc
            yield doc.key, doc.fingerprint

    def load(self, key):
        return self._docs.get(key)

    def notes(self) -> list[str]:
        out = []
        if self.skipped:
            out.append(f"{self.skipped} line(s) left out: not a JSON object")
        if self.repeated:
            out.append(f"{self.repeated} record(s) repeat the key of another; kept with ~2, ~3... after the key")
        return out


class JsonlSource(RecordSource):
    kind = "jsonl"

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if "path" not in config:
            raise ConfigError(f"source {name!r}: a jsonl source needs `path` (a file or a glob)")
        self.pattern = str(resolve_path(root, config["path"]))

    def describe(self):
        return f"jsonl {self.pattern}"

    def missing(self):
        return None if MAGIC.search(self.pattern) or Path(self.pattern).is_file() else f"no file at {self.pattern}"

    def _files(self) -> list[tuple[str, Path]]:
        if not MAGIC.search(self.pattern):
            p = Path(self.pattern)
            if not p.is_file():
                raise ConfigError(f"source {self.name!r}: no file at {p}")
            return [(p.name, p)]
        prefix = self.pattern[: MAGIC.search(self.pattern).start()]
        base = Path(prefix) if prefix.endswith(("/", "\\")) else Path(prefix).parent
        files = sorted(Path(f) for f in glob.glob(self.pattern, recursive=True) if Path(f).is_file())
        return [(f.relative_to(base).as_posix(), f) for f in files]

    def records(self):
        # with a glob, keys start with the file: ids are unique within a file, and the keys of one file must
        # not change the day a second file arrives
        prefixed = bool(MAGIC.search(self.pattern))
        for rel, path in self._files():
            prefix = f"{rel}:" if prefixed else ""
            for fallback, rec in self._read(path):
                if isinstance(rec, dict):
                    yield prefix, fallback, rec
                else:
                    self.skipped += 1

    @staticmethod
    def _read(path):
        """(fallback key, record) from JSON Lines, or from a file that is one JSON array (Slack's export)."""
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            head = fh.read(1)
            while head.isspace():
                head = fh.read(1)
            fh.seek(0)
            if head == "[":
                try:
                    items = json.load(fh)
                except json.JSONDecodeError:
                    items = None
                if isinstance(items, list):
                    yield from ((f"r{n}", rec) for n, rec in enumerate(items, 1))
                    return
                fh.seek(0)
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield f"L{n}", json.loads(line)
                except json.JSONDecodeError:
                    yield f"L{n}", None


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

    def missing(self):
        return None if self.path.is_file() else f"no database at {self.path}"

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
