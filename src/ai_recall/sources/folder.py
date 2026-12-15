"""A folder of text files: notes, docs, transcripts, code, logs.

    [[sources]]
    name = "notes"
    kind = "folder"
    path = "~/notes"
    include = ["**/*.md", "**/*.txt"]       # the default
    exclude = ["archive/**"]                 # on top of .git, node_modules and the like
    max_bytes = 2000000                      # bigger files are skipped
    max_age_days = 3                         # optional: only files changed in the last 3 days

A file changes when its size or modification time does. With `max_age_days`, older files leave the
index: useful for daily logs whose content is later rolled into another file that is indexed too. Markdown (.md, .markdown) is cut at headings,
.log files line by line, the rest at blank lines. Files that look binary are skipped.
"""

from __future__ import annotations

import os
import re
import time
from fnmatch import fnmatchcase
from pathlib import Path

from ..config import ConfigError, resolve_path
from . import Document, Source

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".idea",
    ".vs",
    ".recall",
    ".pytest_cache",
    ".mypy_cache",
}
MARKDOWN = {".md", ".markdown", ".mdx"}
LOGS = {".log"}
CODE = {
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".cs",
    ".java",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".sql",
    ".sh",
    ".ps1",
    ".css",
    ".html",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".xml",
}
H1 = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.M)


def _matches(rel: str, patterns: list[str]) -> bool:
    # fnmatch's * also crosses "/", so "**/*.md" works at any depth once a leading "/" is added
    return any(fnmatchcase(rel, p) or fnmatchcase("/" + rel, p) for p in patterns)


class FolderSource(Source):
    kind = "folder"

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if "path" not in config:
            raise ConfigError(f"source {name!r}: a folder source needs `path`")
        self.path = resolve_path(root, config["path"])
        self.include = list(config.get("include") or ["**/*.md", "**/*.txt"])
        self.exclude = list(config.get("exclude") or [])
        self.max_bytes = int(config.get("max_bytes", 2_000_000))
        age = config.get("max_age_days")
        self.min_mtime = None if age is None else time.time() - float(age) * 86400
        # without "**", a pattern says how deep files can be: do not walk below that
        self.max_depth = None if any("**" in p for p in self.include) else max(p.count("/") for p in self.include)

    def describe(self):
        return f"folder {self.path}"

    def _files(self):
        if not self.path.is_dir():
            raise ConfigError(f"source {self.name!r}: {self.path} is not a folder")
        for folder, dirs, files in os.walk(self.path):
            rel_dir = os.path.relpath(folder, self.path).replace(os.sep, "/")
            rel_dir = "" if rel_dir == "." else rel_dir + "/"
            if self.max_depth is not None and rel_dir.count("/") >= self.max_depth:
                dirs[:] = []
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not _matches(rel_dir + d + "/", self.exclude)]
            for f in files:
                rel = rel_dir + f
                if _matches(rel, self.include) and not _matches(rel, self.exclude):
                    yield rel, Path(folder) / f

    def scan(self):
        for rel, full in self._files():
            try:
                st = full.stat()
            except OSError:
                continue
            if st.st_size > self.max_bytes or (self.min_mtime is not None and st.st_mtime < self.min_mtime):
                continue
            yield rel, f"{st.st_size}:{st.st_mtime_ns}"

    def load(self, key):
        full = self.path / key
        try:
            st = full.stat()
            raw = full.read_bytes()
        except OSError:
            return None
        if b"\0" in raw[:4096]:
            return None
        text = raw.decode("utf-8", "replace")
        ext = full.suffix.lower()
        kind = "markdown" if ext in MARKDOWN else "log" if ext in LOGS else "code" if ext in CODE else "text"
        title = full.name
        if kind == "markdown":
            m = H1.search(text[:4000])
            if m:
                title = m.group(1).strip()
        return Document(
            key=key,
            text=text,
            title=title,
            time=st.st_mtime,
            uri=full.resolve().as_uri(),
            kind=kind,
            fingerprint=f"{st.st_size}:{st.st_mtime_ns}",
        )
