"""A folder of text files: notes, docs, transcripts, code, logs.

    [[sources]]
    name = "notes"
    kind = "folder"
    path = "~/notes"
    include = ["**/*.md", "**/*.txt"]       # the default
    exclude = ["archive/**"]                 # on top of .git, node_modules and the like
    max_bytes = 2000000                      # bigger files are skipped
    max_age_days = 3                         # optional: only files changed in the last 3 days

Patterns are paths from the folder, with case ignored: `*` and `?` stay within one folder, `**` crosses
folders (`**/` also matches none). So `*.md` is the files at the top, `notes/*.md` the ones in notes, and
`**/*.md` all of them; `**/*.tmp` in `exclude` leaves out .tmp files everywhere.

A file changes when its size or modification time does. With `max_age_days`, older files leave the
index: useful for daily logs whose content is later rolled into another file that is indexed too.
Markdown (.md, .markdown, .mdx) is cut at headings, the rest at blank lines, then at lines. UTF-8 and
UTF-16 with a byte order mark are read; files that look binary are left out. A document's time is the
file's modification time, which a fresh `git clone` sets to the time of the clone.
"""

from __future__ import annotations

import codecs
import os
import re
import time
from functools import lru_cache
from urllib.parse import quote
from pathlib import Path

from ..chunking import first_heading
from ..config import ConfigError, as_list, resolve_path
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


@lru_cache(maxsize=256)
def glob_regex(pattern: str) -> re.Pattern:
    """A path pattern as a regex: * and ? within one folder, ** across folders, [...] a set; case ignored."""
    p = pattern.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    out, i = [], 0
    while i < len(p):
        c = p[i]
        if p.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif p.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[" and "]" in p[i + 2 :]:
            end = p.index("]", i + 2)
            body = p[i + 1 : end]
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body.replace("\\", "\\\\")) + "]")
            i = end + 1
        else:
            out.append(re.escape(c))
            i += 1
    return re.compile("".join(out), re.IGNORECASE | re.DOTALL)


def _matches(rel: str, patterns: list[str]) -> bool:
    return any(glob_regex(p).fullmatch(rel) for p in patterns)


def decode(raw: bytes) -> str | None:
    """The text of a file: UTF-8, UTF-16 with a byte order mark, or else Windows-1252 (what Notepad saved as
    "ANSI" for years); None when it looks binary."""
    if raw.startswith(codecs.BOM_UTF8):
        return raw[len(codecs.BOM_UTF8) :].decode("utf-8", "replace")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", "replace")
    if b"\0" in raw[:4096]:
        return None
    text = raw.decode("utf-8", "replace")
    bad = text.count("\ufffd")
    if bad:
        # in cp1252 (an accented word) nearly every byte above 127 breaks UTF-8; in a UTF-8 file with one broken
        # byte (a log cut mid-character) almost none do, and that file stays UTF-8
        high = len(raw) - len(raw.decode("ascii", "ignore"))
        if bad * 2 >= high:
            return raw.decode("cp1252", "replace")
    return text


class FolderSource(Source):
    kind = "folder"

    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if "path" not in config:
            raise ConfigError(f"source {name!r}: a folder source needs `path`")
        self.path = resolve_path(root, config["path"])
        self.include = as_list(config.get("include")) or ["**/*.md", "**/*.txt"]
        self.exclude = as_list(config.get("exclude"))
        self.max_bytes = int(config.get("max_bytes", 2_000_000))
        self.uri = config.get("uri")  # a link for each file, e.g. "https://git.example.com/docs/blob/main/{key}#L{start}-L{end}"
        age = config.get("max_age_days")
        self.max_age = None if age is None else float(age) * 86400  # measured at each scan: `sync --every` runs for days
        # without "**", a pattern says how deep files can be: do not walk below that
        self.max_depth = None if any("**" in p for p in self.include) else max(p.count("/") for p in self.include)
        self.too_big = self.too_old = 0

    def describe(self):
        return f"folder {self.path}"

    def missing(self):
        return None if self.path.is_dir() else f"{self.path} is not a folder"

    def _files(self):
        if not self.path.is_dir():
            raise ConfigError(f"source {self.name!r}: {self.path} is not a folder")
        for folder, dirs, files in os.walk(self.path):
            rel_dir = os.path.relpath(folder, self.path).replace(os.sep, "/")
            rel_dir = "" if rel_dir == "." else rel_dir + "/"
            if self.max_depth is not None and rel_dir.count("/") >= self.max_depth:
                dirs[:] = []
            # sorted, so passages get the same ids, and equal scores the same order, on every file system
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not _matches(rel_dir + d + "/", self.exclude))
            for f in sorted(files):
                rel = rel_dir + f
                if _matches(rel, self.include) and not _matches(rel, self.exclude):
                    yield rel, Path(folder) / f

    def scan(self):
        self.too_big = self.too_old = 0
        min_mtime = None if self.max_age is None else time.time() - self.max_age
        for rel, full in self._files():
            try:
                st = full.stat()
            except OSError:
                yield rel, None  # there, but it cannot be looked at now: not the same as gone
                continue
            if min_mtime is not None and st.st_mtime < min_mtime:
                self.too_old += 1
                continue
            if st.st_size > self.max_bytes:
                self.too_big += 1
                continue
            yield rel, f"{st.st_size}:{st.st_mtime_ns}"

    def notes(self) -> list[str]:
        return [f"{self.too_big} file(s) over max_bytes ({self.max_bytes}) left out"] if self.too_big else []

    def load(self, key):
        """The document, or None when it is not text. A file that cannot be read now (locked by another
        process, say) raises OSError: what it said stays indexed until it can be read again."""
        full = self.path / key
        st = full.stat()
        raw = full.read_bytes()
        text = decode(raw)
        if text is None:
            return None
        ext = full.suffix.lower()
        kind = "markdown" if ext in MARKDOWN else "log" if ext in LOGS else "code" if ext in CODE else "text"
        title = (first_heading(text[:8000], level=1) if kind == "markdown" else None) or full.name
        return Document(
            key=key,
            text=text,
            title=title,
            time=st.st_mtime,
            uri=self.uri.replace("{key}", quote(key)) if self.uri else full.resolve().as_uri(),
            kind=kind,
            fingerprint=f"{st.st_size}:{st.st_mtime_ns}",
        )
