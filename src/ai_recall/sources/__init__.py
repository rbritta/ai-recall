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
from datetime import datetime
from pathlib import Path
from typing import Iterator

from ..config import ConfigError


@dataclass
class Document:
    key: str
    text: str
    title: str = ""
    time: float | None = None
    uri: str = ""
    kind: str = "text"
    fingerprint: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.fingerprint:
            self.fingerprint = fingerprint(self.text, self.title)


def fingerprint(*parts: object) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()


def parse_time(value) -> float | None:
    """Seconds since the epoch, from epoch seconds or milliseconds, or an ISO 8601 date or time."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v / 1000 if v > 1e11 else v
    s = str(value).strip()
    try:
        return parse_time(float(s))
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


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
    return src
