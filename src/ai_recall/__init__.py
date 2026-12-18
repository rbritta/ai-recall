"""ai-recall: one search over everything you keep, by words and by meaning, with sources."""

__version__ = "0.2.0"

from .config import Config, ConfigError, load_config, parse_config  # noqa: E402
from .embedders import EmbedderError  # noqa: E402
from .engine import NotFound, Recall  # noqa: E402
from .indexing import SyncReport  # noqa: E402
from .search import Hit  # noqa: E402
from .store import Busy, IndexTooNew  # noqa: E402
from .sources import Document, LiveSource, Source, fingerprint  # noqa: E402

__all__ = [
    "Busy",
    "Config",
    "ConfigError",
    "Document",
    "EmbedderError",
    "Hit",
    "IndexTooNew",
    "LiveSource",
    "NotFound",
    "Recall",
    "Source",
    "SyncReport",
    "fingerprint",
    "load_config",
    "parse_config",
]
