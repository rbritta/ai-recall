"""The configuration file: where the index lives, how text becomes vectors, and what to search.

A `recall.toml` is found by --config, then $AI_RECALL_CONFIG, then in the working folder or any folder above it.
Relative paths inside it are relative to the file itself, so the same file works from anywhere.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_NAMES = ("recall.toml", ".recall.toml")
SOURCE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
KNOWN_KINDS = ("folder", "jsonl", "sqlite", "http", "python")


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


def resolve_path(root: Path, value: str | os.PathLike) -> Path:
    """`value` with ~ and $VARS expanded, relative to `root` when it is not absolute."""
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
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{p}: {e}") from e
    return parse_config(data, p.parent, p)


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
        seen.add(name)
        sources.append(s)
    unknown = set(data) - {"index", "embedder", "sources", "search"}
    if unknown:
        raise ConfigError(f"unknown top-level keys: {', '.join(sorted(unknown))}")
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
