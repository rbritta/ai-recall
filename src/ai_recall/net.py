"""HTTP for embedders and live sources: JSON in and out, with a deadline for the whole call and a cap on size.

urllib's timeout bounds each socket operation, not the call: a server that sends a byte every second never
times out, and one that sends a gigabyte fills the memory. Here the body is read in pieces as they come,
and the call stops at `timeout` seconds (plus at most one socket wait) or at `max_bytes`.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

MAX_BYTES = 64_000_000


class HttpError(Exception):
    """The service could not be reached, did not answer in time, or answered something that is not JSON.
    `status` is the HTTP status when there was one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def fetch_json(url: str, payload=None, headers: dict | None = None, timeout: float = 10.0, max_bytes: int = MAX_BYTES):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    deadline = time.monotonic() + timeout
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            parts, size = [], 0
            while True:
                piece = r.read1(65536)
                if not piece:
                    break
                size += len(piece)
                if size > max_bytes:
                    raise HttpError(f"the answer is over {max_bytes} bytes")
                parts.append(piece)
                if time.monotonic() > deadline:
                    raise HttpError(f"no complete answer in {timeout:g} s")
    except urllib.error.HTTPError as e:
        raise HttpError(f"HTTP {e.code} {e.reason}", status=e.code) from e
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        reason = getattr(e, "reason", None) or e
        raise HttpError(f"{type(e).__name__}: {reason}") from e
    try:
        return json.loads(b"".join(parts).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HttpError("the answer is not JSON") from e
