"""Taught choices: the document a query should find, learned from the people who use the search.

A program that shows results and sees which one a person took (or which one they corrected it to) tells
the index, and the next time that query, said the same way, finds that document first:

    r.teach("flat white", "menu:espresso-12")                       # it led to this, nobody objected
    r.teach("flat white", "menu:espresso-14", event="corrected")    # no: it was this one
    r.teach("flat white", "menu:espresso-14", scope="ana")          # only for Ana's searches

What each event does to a document, oldest first:

    chosen     +1: the query led to this document and nobody objected
    corrected  +1, and it decides: someone changed the choice to this document
    declared   +1 that no `undone` takes away, and it decides: "by this I mean that"
    undone     -1: a choice taken back (the item it led to was deleted)
    rejected   everything before is forgotten: not this document

Who wins: the latest `corrected` or `declared` that still stands; without one, the document chosen most
often, when it is chosen more often than any other. A tie decides nothing, and nothing is permanent: a
`chosen` after a `rejected` counts again. A document that is no longer indexed is passed over, except the
one the latest correction named: while it cannot be shown (deleted, or outside the dates searched), the
query decides nothing, rather than bring back the document it was corrected away from.

The query is matched as a whole, the way `name_key` folds it, never word by word: "rice" taught to one
document says nothing about "brown rice". With a query plugin, the query is matched as the plugin rewrites
it, so "rice 100 g" and "rice 200 g" are one query when the plugin drops quantities; the log keeps what the
person said. A scope (a person, a team) is searched before the shared one, and a document rejected in a
scope is not brought back by the shared choices.

The choices are a JSON Lines file the program names in the config (`taught = "taught.jsonl"`), not a table
in the index: an index rebuilt from scratch loses nothing, and the log can be read, kept in git and merged.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .search import name_key, parse_ref
from .store import file_lock

EVENTS = ("chosen", "corrected", "declared", "undone", "rejected")


class Taught:
    def __init__(self, path: Path, rewrite=None):
        self.path = Path(path)
        self.rewrite = rewrite  # the query plugin's rewrite: two ways of saying one query are one key
        self._seen = None  # (mtime, size) of the file when it was read
        self._events: dict[tuple[str, str], list[dict]] = {}

    def _load(self) -> None:
        try:
            st = os.stat(self.path)
            seen = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            seen = None
        if seen == self._seen:
            return
        events: dict[tuple[str, str], list[dict]] = {}
        if seen is not None:
            with open(self.path, encoding="utf-8-sig", errors="replace") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                        key = (str(e.get("scope") or ""), self.key(str(e["query"])))
                        source, doc, _ = parse_ref(str(e["ref"]))  # a passage's ref names its document
                        if e["event"] not in EVENTS or not key[1] or not doc:
                            continue
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue  # a line cut short by a crash, or written by hand: the others still count
                    weight = e.get("weight", 1)
                    weight = weight if isinstance(weight, int) and not isinstance(weight, bool) and weight > 0 else 1
                    events.setdefault(key, []).append({"source": source, "key": doc, "event": e["event"], "weight": weight})
        self._events, self._seen = events, seen

    def key(self, query: str) -> str:
        return name_key(self.rewrite(query) if self.rewrite else query)

    def winner(self, query: str, scope: str | None, exists) -> tuple[str, str] | None:
        """(source, key) the query was taught to find: in `scope` first, then in the shared scope. `exists`
        says whether a (source, key) can be shown (indexed, and in the sources and dates searched)."""
        self._load()
        q = self.key(query)
        rejected: set = set()
        for sc in dict.fromkeys([scope or "", ""]):
            found, out = self._decide(self._events.get((sc, q), []), lambda s, k: (s, k) not in rejected and exists(s, k))
            if found:
                return found
            rejected |= out
        return None

    @staticmethod
    def _decide(events: list[dict], exists) -> tuple[tuple[str, str] | None, set]:
        """The winner of one scope, or None; and the documents this scope rejected last."""
        state: dict[tuple[str, str], dict] = {}
        for n, e in enumerate(events, 1):
            doc = (e["source"], e["key"])
            s = state.setdefault(doc, {"items": 0, "said": 0, "strong": 0, "rejected": False})
            w, ev = e["weight"], e["event"]
            s["rejected"] = ev == "rejected"
            if ev == "rejected":
                s.update(items=0, said=0, strong=0)
            elif ev == "undone":
                s["items"] = max(0, s["items"] - w)
                if not s["items"] and not s["said"]:
                    s["strong"] = 0  # a correction that only stood by the item it led to falls with it
            elif ev == "declared":
                s.update(said=s["said"] + w, strong=n)
            elif ev == "corrected":
                s.update(items=s["items"] + w, strong=n)
            else:
                s["items"] += w
        rejected = {doc for doc, s in state.items() if s["rejected"]}
        strong = [(doc, s) for doc, s in state.items() if s["strong"]]
        if strong:
            # the latest correction decides, and while its document cannot be shown, nothing does
            doc = max(strong, key=lambda x: x[1]["strong"])[0]
            return (doc if exists(*doc) else None), rejected
        alive = [(doc, s) for doc, s in state.items() if s["items"] + s["said"] > 0 and exists(*doc)]
        if not alive:
            return None, rejected
        alive.sort(key=lambda x: -(x[1]["items"] + x[1]["said"]))
        if len(alive) > 1 and alive[1][1]["items"] + alive[1][1]["said"] >= alive[0][1]["items"] + alive[0][1]["said"]:
            return None, rejected
        return alive[0][0], rejected

    def add(self, query: str, ref: str, event: str = "chosen", scope: str | None = None, weight: int = 1) -> dict:
        """Append one event to the log, under a lock other processes respect."""
        if event not in EVENTS:
            raise ValueError(f"event must be one of {', '.join(EVENTS)}, not {event!r}")
        if not self.key(query):
            raise ValueError("query: the words a person searched for are required")
        if isinstance(weight, bool) or not isinstance(weight, int) or weight < 1:
            raise ValueError(f"weight: a whole number of 1 or more, not {weight!r}")
        line = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scope": scope or "",
            "query": query.strip(),
            "ref": ref,
            "event": event,
        }
        if weight != 1:
            line["weight"] = weight
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # a line takes no time to write: a lock held this long is a stuck writer, and the caller should hear it
        with file_lock(self.path.with_name(self.path.name + ".lock"), 5.0, f"another process is writing {self.path.name}"):
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        return line
