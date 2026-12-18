"""Sources: where documents come from.

Two kinds:

- An *indexed* source lists its documents with a cheap fingerprint (`scan`) and loads the ones that
  changed (`load`). ai-recall chunks them, keeps them in its index and searches them itself.
- A *live* source already has its own search (another index, a vector store, a service). ai-recall asks
  it at query time (`search`) and fuses its ranking with the others, so nothing is copied twice.

Built in: folder, jsonl and sqlite (indexed), http (live). Anything else is a Python plugin:
`kind = "python"`, `module = "path/to/plugin.py"`, a class with the same methods. See docs/SOURCES.md.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from ..config import ConfigError
from ..times import parse_time

__all__ = ["Document", "LiveSource", "Source", "as_aliases", "clean", "fingerprint", "make_source", "parse_time"]


@dataclass
class Document:
    """One document. `time` takes epoch seconds or milliseconds, an ISO 8601 string or a datetime; what
    cannot be read as a time becomes None. Text that cannot be stored (half an emoji cut off by an export)
    is repaired, not refused. `aliases`: other names a query may call it by exactly (a product's nickname,
    a person's initials); a document with aliases is found first by its title or any of them."""

    key: str
    text: str
    title: str = ""
    time: float | None = None
    uri: str = ""
    kind: str = "text"
    fingerprint: str = ""
    meta: dict = field(default_factory=dict)
    aliases: list = field(default_factory=list)

    def __post_init__(self):
        self.key = clean(self.key)
        self.text = clean(self.text)
        self.title = clean(self.title)
        self.uri = clean(self.uri)
        self.time = parse_time(self.time)
        self.aliases = list(dict.fromkeys(a for a in (clean(x).strip() for x in as_aliases(self.aliases)) if a))
        if not self.fingerprint:
            # everything that is stored: a record whose time or link changed is indexed again (and the
            # aliases only when there are some, so a document without them keeps the fingerprint it had)
            parts = [self.text, self.title, self.time, self.uri, self.kind] + (["\n".join(self.aliases)] if self.aliases else [])
            self.fingerprint = fingerprint(*parts)


def as_aliases(value) -> list:
    """Aliases as a record or a database row holds them: a list, or text with one per line or "|" between."""
    if value is None:
        return []
    if isinstance(value, str):
        parts = [p for line in value.splitlines() for p in line.split("|")]
    elif isinstance(value, (list, tuple, set)):
        parts = [str(v) for v in value if v is not None]
    else:
        parts = [str(value)]
    return [p.strip() for p in parts if p.strip()]


def clean(value) -> str:
    """A string that UTF-8 and SQLite take: lone surrogates (half of an emoji) become "?"."""
    s = "" if value is None else str(value)
    return s.encode("utf-8", "replace").decode("utf-8") if not s.isascii() else s


def fingerprint(*parts: object) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()


class Source:
    """An indexed source. Subclasses set `kind` and implement scan and load."""

    live = False
    kind = "source"

    def __init__(self, name: str, config: dict, root: Path):
        self.name, self.config, self.root = name, config, Path(root)

    def scan(self) -> Iterator[tuple[str, str]]:
        """(key, fingerprint) for every document. Cheap: a fingerprint changes when the document does."""
        raise NotImplementedError

    def load(self, key: str) -> Document | None:
        raise NotImplementedError

    def describe(self) -> str:
        return self.kind

    def missing(self) -> str | None:
        """What is not there for this source to read (a folder, a file), or None."""
        return None


class LiveSource:
    """A source that searches itself. Subclasses implement search, and open when they can."""

    live = True
    kind = "live"

    def __init__(self, name: str, config: dict, root: Path):
        self.name, self.config, self.root = name, config, Path(root)

    def search(self, query: str, k: int, since: float | None = None, until: float | None = None) -> list[tuple[Document, float]]:
        raise NotImplementedError

    def open(self, key: str) -> Document | None:
        return None

    def describe(self) -> str:
        return self.kind


def make_source(config: dict, root: Path):
    kind = config["kind"]
    name = config["name"]
    if kind == "folder":
        from .folder import FolderSource

        return FolderSource(name, config, root)
    if kind == "jsonl":
        from .records import JsonlSource

        return JsonlSource(name, config, root)
    if kind == "sqlite":
        from .records import SqliteSource

        return SqliteSource(name, config, root)
    if kind == "http":
        from .http import HttpSource

        return HttpSource(name, config, root)
    if kind == "python":
        return _plugin(name, config, root)
    raise ConfigError(f"source {name!r}: unknown kind {kind!r}")


def _plugin(name: str, config: dict, root: Path):
    module = config.get("module")
    if not module:
        raise ConfigError(f"source {name!r}: a python source needs `module` (a .py path or a module name)")
    if str(module).endswith(".py"):
        from ..config import resolve_path

        path = resolve_path(root, module)
        if not path.is_file():
            raise ConfigError(f"source {name!r}: no plugin file at {path}")
        mod_name = f"ai_recall_plugin_{name.replace('-', '_').replace('.', '_')}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(module)
    cls = getattr(mod, config.get("class", "Source"), None)
    if cls is None:
        raise ConfigError(f"source {name!r}: {module} has no class {config.get('class', 'Source')!r}")
    src = cls(name, config, root)
    if not (callable(getattr(src, "search", None)) or (callable(getattr(src, "scan", None)) and callable(getattr(src, "load", None)))):
        raise ConfigError(f"source {name!r}: the plugin needs scan and load (indexed) or search (live)")
    if not hasattr(src, "live"):
        src.live = callable(getattr(src, "search", None)) and not callable(getattr(src, "scan", None))
    src.name = name
    if not isinstance(getattr(src, "config", None), dict):
        src.config = config
    return src
