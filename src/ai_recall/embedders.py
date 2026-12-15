"""Embedders: text in, unit vectors out.

    [embedder]
    kind = "openai"                                    # any OpenAI-compatible /v1/embeddings
    url = "http://127.0.0.1:11434/v1/embeddings"       # Ollama, LM Studio, vLLM, llama.cpp, OpenAI...
    model = "bge-m3"
    api_key_env = "OPENAI_API_KEY"                     # optional: the variable that holds the key
    batch = 32

    [embedder]
    kind = "sentence-transformers"                     # pip install ai-recall[local]
    model = "BAAI/bge-m3"
    device = "cpu"                                     # or "cuda"

Models trained with instructions want them in front of the text, e.g. the e5 family:
`query_prefix = "query: "`, `passage_prefix = "passage: "`.

`kind = "none"` (the default) turns search by meaning off; search by words still works.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import numpy as np

from .config import ConfigError


class EmbedderError(Exception):
    """The embedder could not be reached or answered something unexpected."""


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
        prefix = self.query_prefix if query else self.passage_prefix
        out = []
        for at in range(0, len(texts), self.batch):
            part = [prefix + t for t in texts[at : at + self.batch]]
            out.append(np.asarray(self._embed(part), dtype=np.float32))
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
        self.url = config["url"]
        self.timeout = float(config.get("timeout", 120))
        self.headers = {"Content-Type": "application/json"}
        key_env = config.get("api_key_env")
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise ConfigError(f"embedder: ${key_env} is empty")
            self.headers["Authorization"] = f"Bearer {key}"

    def _embed(self, texts):
        body = json.dumps({"model": self.config["model"], "input": texts}).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise EmbedderError(f"{self.url}: {e}") from e
        if "data" in data:
            rows = sorted(data["data"], key=lambda d: d.get("index", 0))
            vecs = [d["embedding"] for d in rows]
        elif "embeddings" in data:
            vecs = data["embeddings"]
        else:
            raise EmbedderError(f"{self.url}: no `data` or `embeddings` in the answer")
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
                raise EmbedderError("sentence-transformers is not installed: pip install ai-recall[local]") from e
            self._model = SentenceTransformer(self.config["model"], device=self.config.get("device"))
        return self._model

    def _embed(self, texts):
        return self._load().encode(texts, batch_size=self.batch, normalize_embeddings=True, show_progress_bar=False)


KINDS = {"none": NoEmbedder, "openai": OpenAIEmbedder, "sentence-transformers": SentenceTransformersEmbedder}


def make_embedder(config: dict) -> Embedder:
    kind = config.get("kind", "none")
    if kind not in KINDS:
        raise ConfigError(f"embedder: unknown kind {kind!r}; one of {', '.join(KINDS)}")
    return KINDS[kind](config)


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float16).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float16)
