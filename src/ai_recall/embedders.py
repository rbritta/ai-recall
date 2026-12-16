"""Embedders: text in, unit vectors out.

    [embedder]
    kind = "openai"                                    # any OpenAI-compatible /v1/embeddings
    url = "http://127.0.0.1:11434/v1/embeddings"       # Ollama, LM Studio, vLLM, llama.cpp, OpenAI...
    model = "bge-m3"
    api_key_env = "OPENAI_API_KEY"                     # optional: the variable that holds the key
    batch = 32
    timeout = 120                                      # seconds for a batch while indexing
    query_timeout = 15                                 # seconds for a query: a search does not wait longer

    [embedder]
    kind = "sentence-transformers"                     # pip install sentence-transformers
    model = "BAAI/bge-m3"
    device = "cpu"                                     # or "cuda"

Models trained with instructions want them in front of the text, e.g. the e5 family:
`query_prefix = "query: "`, `passage_prefix = "passage: "`.

`kind = "none"` (the default) turns search by meaning off; search by words still works.

    [embedder]
    kind = "recorded"                                  # vectors from a file: tests and CI need no model
    path = "vectors.npz"
    model = "bge-m3"
    record_with = { kind = "openai", url = "http://127.0.0.1:11434/v1/embeddings", model = "bge-m3" }

A recorded embedder fails on a text it has no vector for. With AI_RECALL_RECORD=1 it asks `record_with`
instead and saves the answer, the way a test records a cassette once and replays it after. Several
processes can record into one file at once (an MCP server per agent, say): each save merges with what is
on disk, under a lock.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

from .config import ConfigError
from .net import HttpError, fetch_json

UNSET_VAR = re.compile(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?")
REFUSED = (400, 413, 422)  # the endpoint refused what it was given (a text too long): retrying it is no use


class EmbedderError(Exception):
    """The embedder could not be reached or answered something unexpected. `per_input`: it refused this
    input (a text too long, say), so other inputs may well work."""

    def __init__(self, message: str, per_input: bool = False, public: str = ""):
        super().__init__(message)
        self.per_input = per_input
        self.public = public  # what may be shown to the model: no address, no path


class Embedder:
    kind = "none"
    enabled = True

    def __init__(self, config: dict):
        self.config = config
        self.query_prefix = config.get("query_prefix", "")
        self.passage_prefix = config.get("passage_prefix", "")
        self.batch = int(config.get("batch", 32))

    @property
    def id(self) -> str:
        """Identifies the vectors: when it changes, every vector is made again."""
        return f"{self.kind}:{self.config.get('model', '')}:{self.query_prefix}:{self.passage_prefix}"

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        """Unit vectors for `texts`. Whatever goes wrong inside is an EmbedderError."""
        prefix = self.query_prefix if query else self.passage_prefix
        self.for_query = query
        out = []
        for at in range(0, len(texts), self.batch):
            part = [prefix + t for t in texts[at : at + self.batch]]
            try:
                out.append(np.asarray(self._embed(part), dtype=np.float32))
            except EmbedderError:
                raise
            except Exception as e:
                raise EmbedderError(f"{type(e).__name__}: {e}") from e
            if out[-1].ndim != 2 or out[-1].shape[0] != len(part) or out[-1].shape[1] != out[0].shape[1]:
                raise EmbedderError(f"asked for {len(part)} vectors, got an array of shape {out[-1].shape}")
        if not out:
            return np.zeros((0, 0), dtype=np.float32)
        m = np.vstack(out)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return m / norms

    def _embed(self, texts: list[str]):
        raise NotImplementedError


class NoEmbedder(Embedder):
    kind = "none"
    enabled = False

    def _embed(self, texts):
        raise EmbedderError("no embedder configured")


class OpenAIEmbedder(Embedder):
    """POST {"model", "input": [...]} and read data[].embedding. Ollama's /api/embed answer works too."""

    kind = "openai"

    def __init__(self, config):
        super().__init__(config)
        if not config.get("url") or not config.get("model"):
            raise ConfigError('embedder: kind = "openai" needs `url` and `model`')
        self.url = os.path.expandvars(config["url"])
        unset = UNSET_VAR.search(self.url)
        if unset:
            raise ConfigError(f"embedder: `url` uses {unset.group(0)}, which is not set")
        if not self.url.startswith(("http://", "https://")):
            raise ConfigError(f"embedder: `url` must start with http:// or https://, not {self.url!r}")
        self.timeout = float(config.get("timeout", 120))
        self.query_timeout = float(config.get("query_timeout", 15))
        self.headers = {"Content-Type": "application/json"}
        key_env = config.get("api_key_env")
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise ConfigError(f"embedder: ${key_env} is empty")
            self.headers["Authorization"] = f"Bearer {key}"

    def _embed(self, texts):
        timeout = self.query_timeout if getattr(self, "for_query", False) else self.timeout
        try:
            data = fetch_json(self.url, {"model": self.config["model"], "input": texts}, self.headers, timeout)
        except HttpError as e:
            raise EmbedderError(f"{self.url}: {e}", per_input=e.status in REFUSED) from e
        try:
            if "data" in data:
                rows = sorted(data["data"], key=lambda d: d.get("index", 0))
                vecs = [d["embedding"] for d in rows]
            elif "embeddings" in data:
                vecs = data["embeddings"]
            else:
                raise KeyError("data")
        except (KeyError, TypeError, AttributeError) as e:
            raise EmbedderError(f"{self.url}: no `data` or `embeddings` in the answer") from e
        if len(vecs) != len(texts):
            raise EmbedderError(f"{self.url}: asked for {len(texts)} vectors, got {len(vecs)}")
        return vecs


class SentenceTransformersEmbedder(Embedder):
    kind = "sentence-transformers"

    def __init__(self, config):
        super().__init__(config)
        if not config.get("model"):
            raise ConfigError('embedder: kind = "sentence-transformers" needs `model`')
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise EmbedderError(
                    "sentence-transformers is not installed: pip install sentence-transformers (the `local` extra of ai-recall)"
                ) from e
            self._model = SentenceTransformer(self.config["model"], device=self.config.get("device"))
        return self._model

    def _embed(self, texts):
        return self._load().encode(texts, batch_size=self.batch, normalize_embeddings=True, show_progress_bar=False)


class RecordedEmbedder(Embedder):
    kind = "recorded"

    def __init__(self, config, root=None):
        super().__init__(config)
        if not config.get("path"):
            raise ConfigError('embedder: kind = "recorded" needs `path` (an .npz file)')
        from .config import resolve_path

        self.path = resolve_path(root or Path.cwd(), config["path"])
        self.record_with = config.get("record_with")
        self._inner = None
        self.vectors: dict[str, np.ndarray] = self._read()

    def _read(self) -> dict[str, np.ndarray]:
        if not self.path.is_file():
            return {}
        with np.load(self.path) as data:
            return dict(zip((str(k) for k in data["keys"]), data["vectors"]))

    @property
    def id(self) -> str:
        return f"recorded:{self.config.get('model', '')}:{self.query_prefix}:{self.passage_prefix}"

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()

    def _embed(self, texts):
        keys = [self.key(t) for t in texts]
        missing = [(k, t) for k, t in dict(zip(keys, texts)).items() if k not in self.vectors]
        if missing:
            if os.environ.get("AI_RECALL_RECORD") != "1" or not self.record_with:
                # a text that was never recorded is this text's problem, not the embedder being down: the others go on
                raise EmbedderError(
                    f"{len(missing)} text(s) have no recorded vector in {self.path}; record them with AI_RECALL_RECORD=1 and `record_with`",
                    per_input=True,
                    public="it has no recorded vector",
                )
            if self._inner is None:
                self._inner = make_embedder(self.record_with)
            made = self._inner._embed([t for _, t in missing])
            for (k, _), v in zip(missing, made):
                self.vectors[k] = np.asarray(v, dtype=np.float16)
            self.save()
        return [self.vectors[k].astype(np.float32) for k in keys]

    def save(self):
        """Write the vectors, merged with what other processes saved meanwhile."""
        from .store import file_lock

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.path.with_name(self.path.name + ".lock"), 60, f"{self.path.name} is locked by another process"):
            self.vectors = {**self._read(), **self.vectors}
            keys = sorted(self.vectors)
            tmp = self.path.with_name(self.path.name + ".tmp.npz")
            np.savez_compressed(tmp, keys=np.asarray(keys), vectors=np.stack([self.vectors[k] for k in keys]).astype(np.float16))
            os.replace(tmp, self.path)


KINDS = {"none": NoEmbedder, "openai": OpenAIEmbedder, "sentence-transformers": SentenceTransformersEmbedder, "recorded": RecordedEmbedder}


def make_embedder(config: dict, root=None) -> Embedder:
    kind = config.get("kind", "none")
    if kind not in KINDS:
        raise ConfigError(f"embedder: unknown kind {kind!r}; one of {', '.join(KINDS)}")
    if kind == "recorded":
        return RecordedEmbedder(config, root)
    return KINDS[kind](config)


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float16).tobytes()
