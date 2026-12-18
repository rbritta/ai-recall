# Sources

A source is where documents come from. Every source has a `name` (the first part of each ref it gives, `notes:setup.md#L10-L24`) and a `kind`. These keys work on any source:

| key | what |
|---|---|
| `name` | 1 to 64 letters, digits, dots, dashes or underscores; unique |
| `kind` | `folder`, `jsonl`, `sqlite`, `http` or `python` |
| `embed` | `false` searches it by words only: its passages are never embedded (logs, say) |
| `join` | live sources: `"semantic"` or `"keyword"`, to put its hits in that list instead of a list of its own |
| `weight` | live sources: the weight of its own list in the fusion (default: `alpha`, or `1 - alpha` when there is no search by meaning) |

A key a kind does not take is refused with the closest one it does (`exlude`: did you mean `exclude`?), except in a `python` source, whose plugin reads keys of its own.

There are two families:

- **Indexed** sources (`folder`, `jsonl`, `sqlite`, and plugins with `scan` and `load`) are copied into the index by `ai-recall sync`, chunked, embedded and searched by ai-recall itself. A sync reads only the documents whose fingerprint changed, and embeds only text it has no vector for.
- **Live** sources (`http`, and plugins with `search`) already search their own data. ai-recall asks them at query time, all at once, and fuses their lists with its own, so nothing is copied twice. A live source that fails, times out or answers something else is a warning; the search goes on with the others.

## folder

Text files: notes, docs, transcripts, code, logs.

```toml
[[sources]]
name = "notes"
kind = "folder"
path = "~/notes"
include = ["**/*.md", "**/*.txt"]    # the default
exclude = ["archive/**"]             # on top of .git, node_modules, .venv and the like
max_bytes = 2000000                  # bigger files are left out (the sync report says how many)
max_age_days = 3                     # optional: only files changed in the last 3 days
uri = "https://github.com/acme/handbook/blob/main/{key}#L{start}-L{end}"   # optional: a link for each file
```

- **Patterns** are paths from the folder, case ignored. `*` and `?` stay within one folder, `**` crosses folders, and `**/` also matches none: `*.md` is the files at the top, `notes/*.md` the ones in `notes`, `**/*.md` all of them.
- **Chunks.** Markdown (`.md`, `.markdown`, `.mdx`) is cut at headings, and every passage keeps its heading path ("Error codes > LR-5003 ...") and its line numbers. Other text is cut at blank lines, then at lines, then at a sentence end or a space within a line too long for one passage.
- **Text.** UTF-8, and UTF-8 or UTF-16 with a byte order mark; a file that is not valid UTF-8 and reads as Windows-1252 (what Notepad saves as "ANSI") is read as that. A file that looks binary is left out.
- **Links.** Without `uri`, a document's link is its `file:` path, which the agent never sees. With it, `{key}` becomes the file's path in the folder and `{start}` and `{end}` the lines of the passage, so a hit links to its lines on the git host; a hit without lines drops the fragment that names them.
- **Reading fails.** A file that cannot be read now (locked by another process, a share that is down) keeps what was indexed, and the sync reports it as an error. A folder that comes back empty keeps its documents too, until `ai-recall sync --prune`.
- **Time.** A document's time is the file's modification time. A fresh `git clone` sets it to the time of the clone, so a `since` filter over a cloned folder selects everything. `max_age_days` is measured at each sync, so in `sync --every` a file leaves the index once it is older.

## jsonl and sqlite

Records: one document each, or windows of them.

```toml
[[sources]]
name = "tickets"
kind = "jsonl"
path = "exports/*.jsonl"             # a file or a glob; a .json file holding an array works too
id = "id"                            # a field; without it, the line number
text = "{subject}\n{body}"           # a field, a dotted path ("message.text") or a template
title = "subject"
time = "created_at"                  # epoch seconds or milliseconds, ISO 8601
uri = "https://tickets.example.com/{id}"
aliases = "nicknames"                # optional: other names a query may say exactly (a list, or "a | b")
exact = true                         # optional: a query that is a title or alias puts it first

[[sources]]
name = "chat"
kind = "sqlite"
path = "chat.db"
query = "SELECT id, body AS text, sender AS title, sent_at AS time, chat FROM messages"
window = { group = "chat", gap = 1200, max_records = 15, max_chars = 1000 }
```

- **Keys.** The `id` field, or the line (`L12`) or position (`r12`) without one. With a glob, every key starts with its file (`2026-12.jsonl:7`), so the keys of one file do not change when another file arrives. Two records with the same key are both kept, the second as `7~2`, and the sync report says so, as it says how many lines were not JSON objects.
- **Windows.** Chat-like records are too short to mean much one by one ("yes", "sent it"). A `window` joins consecutive records of the same `group` into one document, closed after `gap` seconds of silence or when it holds `max_records` records or `max_chars` characters. Each line is "title: text", so the speaker stays in the text.
- **sqlite** opens the database read-only and runs `query`; its columns are the fields.
- **Names.** With `aliases` (or `exact = true`), a query that is a record's title or one of its aliases, as a whole, puts it first, found by the search or not, with `why` = `name` or `alias`. `aliases` turns `exact` on; a source with a `window` has no names (a window's title is its chat's, shared by all its windows). A folder can say `exact = true` too, by its documents' titles. A plugin's `Document(aliases=[...])` does the same for its documents.

## http

A live source: any service that already searches its own data.

```toml
[[sources]]
name = "wiki"
kind = "http"
url = "http://127.0.0.1:8080/search"
open_url = "http://127.0.0.1:8080/doc"       # optional: what `open` asks for one document
headers = { Authorization = "Bearer ${WIKI_TOKEN}" }
timeout = 10                                  # seconds for the whole answer, not each read
max_bytes = 20000000
join = "semantic"                             # optional, see above
```

The search request is a POST with a JSON body:

```json
{"query": "how do we rotate the keys", "k": 50, "since": 1764547200, "until": null}
```

`since` and `until` are epoch seconds or `null`. The answer is the best results first:

```json
{"results": [
  {"key": "security/keys", "text": "Keys are rotated every 90 days...", "title": "Key rotation",
   "time": "2026-11-02T10:00:00Z", "uri": "https://wiki.example.com/security/keys", "score": 0.83}
]}
```

- `key` and `text` are required; a result without them, or with a score that is not a finite number, is left out and counted in a warning.
- `time` is epoch seconds or milliseconds, or ISO 8601.
- `score` is the service's own score, higher is better. Unless the source sets `join`, its list is standardized on its own, so its scale does not matter. With `join = "semantic"` its scores must be cosines from the same embedding model as ours; with `join = "keyword"`, BM25.
- `open_url` is called with `GET ?key=<key>` and answers one result object; a 404 means there is no such document.
- `${VAR}` in `url`, `open_url` and `headers` is the environment variable; one that is not set is a configuration error, never sent along as text.
- A `uri` that is a web link (`http://` or `https://` to a host outside this machine and its network) reaches the agent; any other is kept from it.

## python

Anything else is a plugin: a Python file, or an importable module, with a class.

```toml
[[sources]]
name = "memory"
kind = "python"
module = "plugins/memory.py"         # a .py path, relative to recall.toml, or a module name
class = "Memory"                     # the default is "Source"
# any other key is the plugin's own: it gets the whole table as `config`
```

The class is built as `Memory(name, config, root)`, where `config` is the source's table and `root` the folder of `recall.toml`. Subclassing `ai_recall.Source` or `ai_recall.LiveSource` is optional.

An **indexed** plugin has `scan()` and `load(key)`:

```python
from ai_recall import Document, Source, fingerprint


class Notes(Source):
    def scan(self):
        """(key, fingerprint) for every document. Cheap: a fingerprint changes when the document does."""
        for note in my_store.list():
            yield note.id, fingerprint(note.updated_at, note.size)

    def load(self, key):
        """The document, or None when it is gone or should not be indexed."""
        note = my_store.get(key)
        return Document(key=key, text=note.body, title=note.title, time=note.updated_at, uri=note.url) if note else None

    def notes(self):
        """Optional: lines for the sync report (what was skipped, and why)."""
        return []
```

A **live** plugin has `search(query, k, since, until)` and, optionally, `open(key)`:

```python
from ai_recall import Document, LiveSource


class Memory(LiveSource):
    timeout = 10  # seconds: the search waits this long, plus 2, for the slowest live source (default 10)

    def search(self, query, k, since=None, until=None):
        hits = my_memory.search(query, limit=k, after=since, before=until)
        return [(Document(key=h.id, text=h.text, title=h.topic, time=h.created), h.score) for h in hits]

    def open(self, key):
        h = my_memory.get(key)
        return Document(key=key, text=h.text, title=h.topic, time=h.created) if h else None
```

- `search` returns `(Document, score)` pairs, best first, higher is better. It runs in a thread, at the same time as the other live sources, so it must not share a connection that is not thread-safe: open one per call. Whatever it raises, or returns that is not a `(Document, finite score)` pair, becomes a warning.
- `Document.time` takes epoch seconds or milliseconds, an ISO 8601 string or a `datetime`; what cannot be read as a time becomes no time, never an error. Text with half an emoji (a lone surrogate) is repaired, not refused.
- A plugin's `print` does not break the MCP server: while it serves, standard output goes to standard error.

## Query plugin

Not a source: a class that sees every query and its hits, named in `[search]`.

```toml
[search]
plugin = "plugins/menu_query.py"     # a .py path, relative to recall.toml
plugin_class = "MenuQuery"           # the default is "Plugin"
```

```python
import re


class MenuQuery:
    def __init__(self, search, root):
        """`search` is the [search] table, `root` the folder of recall.toml."""

    def rewrite(self, query):
        """What to search for: the quantity goes, the words stay. None searches the query as written."""
        return re.sub(r"\d+\s*(g|ml)\b", " ", query)

    def rerank(self, query, hits):
        """The hits to show, in order: drop or move them. Hits it was not given, or gives twice, are left out."""
        return [h for h in hits if not h.title.startswith("Discontinued")]
```

Either method may be left out, not both. `rerank` gets the best `pool` passages (50 by default, at least twice `k`) before repeats are folded and before `per_doc` spreads documents out, so a passage it drops takes nothing with it; what it keeps is folded and spread as usual, and the first `k` are the answer. A document a query names exactly or was taught to find comes first before `rerank` sees the list, and `rerank` may still drop it. An exception, or an answer of the wrong type, is a warning in the search's answer, and the search goes on with the query as written or the hits in its own order.

The file runs once per process (again when it changes), and the class is built each time the index is opened. A file that cannot be run, a missing class or a constructor that raises is a configuration error, as a bad key is: the index does not open, for a sync either. `[search]` refuses keys it does not know, so a plugin's own settings go in a file of its own.
