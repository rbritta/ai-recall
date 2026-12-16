"""HTTP for embedders and live sources: JSON in and out, with a deadline for the whole call and a cap on size.

urllib's timeout bounds each socket operation, not the call: a server that sends a byte every second (in its
headers or its body) never times out, and one that sends a gigabyte fills the memory. Here a watchdog closes
the connection at the deadline, wherever the call is, and the body is read in pieces up to `max_bytes`.
Redirects are not followed: neither API redirects, and following one would carry the credentials elsewhere.
"""

from __future__ import annotations

import http.client
import json
import threading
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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HttpError(f"redirected to {newurl}; not followed (it would carry the credentials)", status=code)


class _Watched:
    """The connections of one call, so the watchdog can close them at the deadline."""

    def __init__(self):
        self.socks: list = []  # urllib lets go of the connection's socket once the headers are in: keep it here
        self.expired = False

    def factory(self, cls):
        watched = self

        class Conn(cls):
            def connect(self):
                super().connect()
                watched.socks.append(self.sock)

        return Conn

    def expire(self):
        self.expired = True
        for sock in self.socks:
            try:
                sock.shutdown(2)  # wakes a read that is blocked on it, in any thread
            except OSError:
                pass


def _opener(watched: _Watched):
    class Http(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(watched.factory(http.client.HTTPConnection), req)

    class Https(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(watched.factory(http.client.HTTPSConnection), req, context=self._context)

    return urllib.request.build_opener(_NoRedirect, Http, Https)


def fetch_json(url: str, payload=None, headers: dict | None = None, timeout: float = 10.0, max_bytes: int = MAX_BYTES):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    watched = _Watched()
    dog = threading.Timer(timeout, watched.expire)
    dog.daemon = True
    dog.start()
    started = time.monotonic()
    try:
        with _opener(watched).open(req, timeout=timeout) as r:
            parts, size = [], 0
            while True:
                piece = r.read1(65536)
                if not piece:
                    break
                size += len(piece)
                if size > max_bytes:
                    raise HttpError(f"the answer is over {max_bytes} bytes")
                parts.append(piece)
    except HttpError:
        raise
    except urllib.error.HTTPError as e:
        raise HttpError(f"HTTP {e.code} {e.reason}", status=e.code) from e
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as e:
        if watched.expired or time.monotonic() - started >= timeout:
            raise HttpError(f"no complete answer in {timeout:g} s") from e
        reason = getattr(e, "reason", None) or e
        raise HttpError(f"{type(e).__name__}: {reason}") from e
    finally:
        dog.cancel()
    if watched.expired:
        raise HttpError(f"no complete answer in {timeout:g} s")
    try:
        return json.loads(b"".join(parts).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HttpError("the answer is not JSON") from e
