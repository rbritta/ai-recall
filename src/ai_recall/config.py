"""The configuration file: where the index lives, how text becomes vectors, and what to search.

A `recall.toml` is found by --config, then $AI_RECALL_CONFIG, then in the working folder or any folder above it.
Relative paths inside it are relative to the file itself, so the same file works from anywhere.
"""

from __future__ import annotations

import difflib
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_NAMES = ("recall.toml", ".recall.toml")
SOURCE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
KNOWN_KINDS = ("folder", "jsonl", "sqlite", "http", "python")

# The keys each table takes. A key outside them is a typo (`exlude` would index what was meant to stay
# out), so it is refused with the closest known key. A python plugin reads keys of its own: not checked.
SOURCE_KEYS = {"name", "kind", "embed", "join", "weight"}
RECORD_KEYS = {"path", "text", "id", "title", "time", "uri", "window"}
KIND_KEYS = {
    "folder": ({"path"}, {"include", "exclude", "max_bytes", "max_age_days"}),
    "jsonl": ({"path"}, RECORD_KEYS),
    "sqlite": ({"path", "query"}, RECORD_KEYS),
    "http": ({"url"}, {"open_url", "headers", "timeout", "max_bytes"}),
    "python": ({"module"}, None),
}
WINDOW_KEYS = {"group", "gap", "max_records", "max_chars"}
EMBEDDER_KEYS = {
    "none": set(),
    "openai": {"url", "model", "api_key_env", "timeout", "query_timeout"},
    "sentence-transformers": {"model", "device"},
    "recorded": {"path", "model", "record_with"},
}
EMBEDDER_COMMON = {"kind", "query_prefix", "passage_prefix", "batch"}
# key: (type, low, high, what it means), low and high inclusive
SEARCH_KEYS = {
    "alpha": (float, 0.0, 1.0, "the weight of search by meaning, from 0 to 1"),
    "fusion": (str, None, None, 'one of "zscore", "convex" or "rrf"'),
    "rrf_k": (float, 1.0, 1000.0, "the rank fusion constant, 1 or more"),
    "per_doc": (int, 0, 1000, "passages of one document before the others, 0 for no limit"),
    "pool": (int, 1, 10000, "candidates taken from each list before fusing"),
    "common_share": (float, 0.0, 1.0, "the share of passages above which a word is too common to require"),
    "max_chars": (int, 200, 100000, "the most characters in one passage"),
    "vectors": (str, None, None, 'how vectors are kept in memory: "float32" or "float16"'),
}
SEARCH_CHOICES = {"fusion": ("zscore", "convex", "rrf"), "vectors": ("float32", "float16")}


class ConfigError(Exception):
    """The configuration is missing or wrong; the message says what to fix."""


@dataclass
class Config:
    root: Path
    index: Path
    embedder: dict = field(default_factory=lambda: {"kind": "none"})
    sources: list[dict] = field(default_factory=list)
    search: dict = field(default_factory=dict)
    path: Path | None = None


def as_list(value) -> list:
    """A setting that takes a list, written as one value: `include = "**/*.md"` is one pattern, not its
    letters."""
    if value is None or value == "":
        return []
    return [value] if isinstance(value, str) else list(value)


def resolve_path(root: Path, value: str | os.PathLike) -> Path:
    """`value` with ~ and $VARS expanded, relative to `root` when it is not absolute."""
    if any(c < " " for c in str(value)):  # "C:\notes" in double quotes: TOML read \n as a line break
        raise ConfigError(f"the path {value!r} has a control character" + WINDOWS_PATH)
    p = Path(os.path.expandvars(str(value))).expanduser()
    return p if p.is_absolute() else (Path(root) / p)


def find_config(explicit: str | os.PathLike | None = None, cwd: str | os.PathLike | None = None) -> Path | None:
    for given in (explicit, os.environ.get("AI_RECALL_CONFIG")):
        if given:
            p = Path(given).expanduser()
            if not p.is_file():
                raise ConfigError(f"no config file at {p}")
            return p
    here = Path(cwd or os.getcwd()).resolve()
    for folder in (here, *here.parents):
        for name in CONFIG_NAMES:
            if (folder / name).is_file():
                return folder / name
    return None


def load_config(path: str | os.PathLike | None = None, cwd: str | os.PathLike | None = None) -> Config:
    p = find_config(path, cwd)
    if p is None:
        raise ConfigError("no recall.toml in this folder or above it: run `ai-recall init`, or pass --config")
    try:
        text = p.read_text(encoding="utf-8-sig")  # -sig: Notepad's BOM is not an error
    except UnicodeDecodeError as e:
        raise ConfigError(f"{p}: not UTF-8 text ({e.reason}); save it as UTF-8") from e
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        at = re.search(r"at line (\d+)", str(e))
        line = text.splitlines()[int(at.group(1)) - 1] if at and int(at.group(1)) <= len(text.splitlines()) else ""
        raise ConfigError(f"{p}: {e}" + (WINDOWS_PATH if "\\" in line and '"' in line else "")) from e
    return parse_config(data, p.parent, p)


WINDOWS_PATH = "; a Windows path in double quotes needs its backslashes doubled, or single quotes: path = 'C:\\notes'"


def _check_keys(where: str, table: dict, allowed: set) -> None:
    for key in table:
        if key not in allowed:
            close = difflib.get_close_matches(key, sorted(allowed), n=1)
            hint = f"; did you mean {close[0]!r}?" if close else f"; it takes {', '.join(sorted(allowed))}"
            raise ConfigError(f"{where}: unknown key {key!r}{hint}")


def _check_search(search: dict) -> None:
    _check_keys("[search]", search, set(SEARCH_KEYS))
    for key, value in search.items():
        kind, low, high, means = SEARCH_KEYS[key]
        if kind is str:
            if value not in SEARCH_CHOICES[key]:
                raise ConfigError(f"[search] {key}: {means}, not {value!r}")
            continue
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and (kind is float or float(value).is_integer())
        if not ok or not low <= value <= high:
            raise ConfigError(f"[search] {key}: {means} ({low:g} to {high:g}), not {value!r}")


def _check_source(s: dict) -> None:
    name, kind = s["name"], s["kind"]
    required, optional = KIND_KEYS[kind]
    if optional is not None:
        _check_keys(f"source {name!r}", s, SOURCE_KEYS | required | optional)
    missing = sorted(k for k in required if s.get(k) in (None, ""))
    if missing:
        raise ConfigError(f"source {name!r}: kind = {kind!r} needs {', '.join(f'`{k}`' for k in missing)}")
    if "window" in s and isinstance(s["window"], dict):
        _check_keys(f"source {name!r} window", s["window"], WINDOW_KEYS)
    weight = s.get("weight")
    if weight is not None and (isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 10):
        raise ConfigError(f"source {name!r}: weight is a number from 0 to 10, not {weight!r}")
    for key in ("include", "exclude"):
        if key in s and not (isinstance(s[key], list) and all(isinstance(v, str) for v in s[key])) and not isinstance(s[key], str):
            raise ConfigError(f'source {name!r}: {key} is a list of patterns, e.g. ["**/*.md"]')


def _check_embedder(embedder: dict) -> None:
    kind = embedder.get("kind", "none")
    if kind in EMBEDDER_KEYS:  # an unknown kind is refused, with the list, when the embedder is made
        _check_keys(f"[embedder] kind = {kind!r}", embedder, EMBEDDER_COMMON | EMBEDDER_KEYS[kind])
    for key in ("batch", "timeout", "query_timeout"):
        value = embedder.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0):
            raise ConfigError(f"[embedder] {key}: a number above 0, not {value!r}")


def parse_config(data: dict, root: str | os.PathLike, path: Path | None = None) -> Config:
    root = Path(root)
    embedder = dict(data.get("embedder") or {})
    embedder.setdefault("kind", "none")
    sources, seen = [], set()
    for i, raw in enumerate(data.get("sources") or [], 1):
        s = dict(raw)
        name, kind = s.get("name"), s.get("kind")
        if not isinstance(name, str) or not SOURCE_NAME.match(name):
            raise ConfigError(f"source #{i}: `name` must be 1-64 letters, digits, dot, dash or underscore")
        if name in seen:
            raise ConfigError(f"source {name!r} is defined twice")
        if kind not in KNOWN_KINDS:
            raise ConfigError(f"source {name!r}: `kind` must be one of {', '.join(KNOWN_KINDS)}")
        _check_source(s)
        seen.add(name)
        sources.append(s)
    _check_keys("recall.toml", data, {"index", "embedder", "sources", "search"})
    _check_embedder(embedder)
    _check_search(dict(data.get("search") or {}))
    return Config(
        root=root,
        index=resolve_path(root, data.get("index", ".recall/index.db")),
        embedder=embedder,
        sources=sources,
        search=dict(data.get("search") or {}),
        path=path,
    )


STARTER = """\
# ai-recall: what to search, and how.
# Paths are relative to this file. Docs: https://github.com/rbritta/ai-recall

index = ".recall/index.db"

[embedder]
# "none" searches by words only. To search by meaning too, point it at any
# OpenAI-compatible embeddings endpoint (Ollama, LM Studio, vLLM, OpenAI), or
# install ai-recall[local] and use kind = "sentence-transformers".
kind = "none"
# kind = "openai"
# url = "http://127.0.0.1:11434/v1/embeddings"
# model = "bge-m3"

[[sources]]
name = "notes"
kind = "folder"
path = "."
include = ["**/*.md", "**/*.txt"]
"""
