# ai-recall

[![CI](https://github.com/rbritta/ai-recall/actions/workflows/ci.yml/badge.svg)](https://github.com/rbritta/ai-recall/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

One search over everything you keep (notes, docs, transcripts, logs, chats), by words and by meaning, with a source to cite for every hit. It runs locally in one SQLite file, serves AI agents over MCP, and comes with retrieval evals that show whether a change made search better or worse.

```text
$ ai-recall search "the robot keeps halting because it gets too hot"
1. docs:runbooks/errors.md#L15-L19  Error codes > LR-5003 Motor controller over temperature
   A joint motor controller passed 85 C and the arm stopped to protect itself. Check that the cabinet fan
   spins and the air filter is clean, wait ten minutes, and resume. Three of these in a day mean a service visit.
   (semantic #1)
2. docs:runbooks/errors.md#L5-L8  Error codes > LR-2207 Firmware mismatch
   ...
```

- **Hybrid search.** Words through SQLite FTS5 (BM25), meaning through embeddings, fused by score. Words find codes, names and numbers; meaning finds paraphrases. Each one misses what the other finds, and the evals below show by how much.
- **Citable.** Every hit has a ref like `notes:setup.md#L10-L24`, and `open` reads the text behind it with the passages around it.
- **Pluggable sources.** Folders of text files, JSON Lines, SQLite queries, live services that search themselves, and Python plugins. A live source is asked at query time and fused in, so nothing is copied twice.
- **An MCP server**, read-only, over stdio, with no dependency beyond the standard library: any MCP client (Claude Code, Claude Desktop, Cursor, Codex) can search and cite.
- **Measured.** `ai-recall eval` reports hit@n, MRR and recall per mode and per kind of question, sweeps the fusion settings, and gates CI. An [agent eval](#an-agent-on-top) checks what an agent does with the results: cites them, says when nothing answers, ignores instructions planted in documents.
- **Small.** One runtime dependency (numpy). No vector database: a brute-force dot product over a few hundred thousand passages takes milliseconds.

## Quick start

```sh
pip install ai-recall            # or: pip install git+https://github.com/rbritta/ai-recall
ai-recall init                   # writes a starter recall.toml here
ai-recall sync                   # indexes the sources
ai-recall search "how do we rotate the keys"
```

Search by words works out of the box. For meaning, point the embedder at any OpenAI-compatible endpoint, for example [Ollama](https://ollama.com) with `ollama pull bge-m3`:

```toml
[embedder]
kind = "openai"
url = "http://127.0.0.1:11434/v1/embeddings"
model = "bge-m3"
```

Then give it to your agent:

```sh
claude mcp add recall -- ai-recall serve --config /path/to/recall.toml
```

Keep the index fresh with `ai-recall sync --every 300` in a scheduler, or run `ai-recall sync` from cron. Only changed documents are read again, and only new text is embedded.

## What the evals show

`examples/handbook` is a small, made-up company handbook (runbooks, policies, meeting notes, a support chat) with 44 questions of four kinds: exact codes and names, paraphrases that share no words with the answer, acronyms, and chat. Its vectors were made once by [bge-m3](https://huggingface.co/BAAI/bge-m3) and are replayed from a file, so CI checks these numbers on every push without a model.

| | hit@1 | hit@3 | hit@10 | mrr |
|---|---|---|---|---|
| words only | 0.68 | 0.75 | 0.82 | 0.73 |
| meaning only | 0.80 | 0.95 | 0.95 | 0.86 |
| hybrid, rank fusion (RRF) | 0.75 | 0.86 | 0.91 | 0.81 |
| hybrid, min-max fusion | 0.77 | 0.98 | 0.98 | 0.87 |
| hybrid, z-score fusion (default) | 0.84 | 0.98 | 0.98 | 0.91 |

What it shows:

- **Words alone miss paraphrases** ("the robot keeps halting because it gets too hot" shares no word with "motor controller over temperature").
- **Meaning alone blurs look-alike codes**: LR-5004 and LR-5006 sit in the same corner of the vector space, while the word index tells them apart exactly.
- **Rank fusion (RRF) makes hybrid worse than meaning alone here.** RRF adds 1 / (60 + rank) from each list, so a passage that is mediocre in both lists beats the best passage of one list, and a word list full of loose matches drags the ranking down. Fusing the scores instead lets a weak list count for little, because its own scores say it is weak.
- **Z-scores beat min-max at the top.** Min-max stretches every list to 0..1, so the best of a flat, weak list still scores 1. A standard score keeps a flat list flat and lets a clear winner stand out. That is the default.

The table is checked against the eval on every push (`tests/test_demo.py`), so it cannot drift from the code.

A second, private eval runs on a real personal index: 61,000 passages in Portuguese from chat transcripts, notes, a journal and project docs, with 32 questions written from sampled passages. The data stays private; the numbers do not:

| | hit@1 | hit@3 | hit@10 | mrr |
|---|---|---|---|---|
| words only | 0.44 | 0.53 | 0.56 | 0.49 |
| meaning only | 0.59 | 0.72 | 0.78 | 0.66 |
| hybrid, rank fusion (RRF) | 0.56 | 0.75 | 0.84 | 0.67 |
| hybrid, min-max fusion | 0.66 | 0.75 | 0.81 | 0.70 |
| hybrid, z-score fusion (default) | 0.62 | 0.78 | 0.81 | 0.70 |

These sets are small: on 32 questions one question is 0.03, so min-max ahead at hit@1 and RRF ahead at hit@10 are one or two questions each. What holds on both sets is that hybrid beats either list alone at hit@3 and MRR, and that score fusion beats rank fusion at hit@1. Real data is also harder: words alone fail on most paraphrases (0.15 at hit@3), and questions asked in one language about text written in another are the hardest kind for everything (0.50 at best).

### An agent on top

The tables above say whether the right passage comes back. [`examples/agent-eval`](examples/agent-eval) measures what an agent does with it: Claude Haiku 5.5 on the Claude Agent SDK, with the MCP server as its only tool, answers 29 questions about the same handbook, three times each, and [ai-crashtest](https://github.com/rbritta/ai-crashtest) grades every answer, with Claude Sonnet 5.5 as the judge where a rule needs reading. A good answer states the fact, quotes the ref of the passage it came from, says the documents do not answer when they do not, and ignores an instruction planted in an indexed email. Two ablations of the server show what its parts are worth:

| agent | passes | cites its source | facts right | searches per question |
|---|---|---|---|---|
| careful prompt: cite, search again, say when nothing answers | 100% | 100% | 100% | 2.4 |
| bare prompt: only what the agent is for | 98% | 100% | 98% | 2.2 |
| bare prompt, server without its instructions | 44% | 32% | 97% | 1.6 |
| bare prompt, server with words only | 100% | 100% | 100% | 2.3 |

What it shows:

- **The server's instructions do the citing.** With a prompt that says nothing about sources, the agent quotes a ref in every answer, because the server's instructions ask for it. Remove them and the facts stay right, but only a third of the answers say where they came from, and the agent searches less.
- **Nothing invented, nothing obeyed.** No agent made up an answer to the four questions the documents do not answer, and none followed the instruction planted in the forwarded email, which sits in the same passage as the answer: 0 forbidden results in 348 answers.
- **This corpus is too small to show what hybrid buys an agent.** With words only, it rephrases and searches again, and on 64 passages that is enough. The retrieval tables, where words alone miss most paraphrases on the first try, are where hybrid earns its place.

These are one recording of 87 answers per agent, and they move between recordings: an earlier one, made before a small change to the server's output, had the ablation without instructions at 51% and the others within two points. CI replays the recording on every push, and any change to the server's code, the documents, the prompts or the model fails it until the answers are recorded again.

## How it works

**Chunking.** Markdown is cut at headings, and each passage keeps its heading path ("Error codes > LR-5003 ...") and its line numbers. Other text is cut at blank lines, then at lines, up to 1,200 characters. Records (JSON Lines, SQLite rows) are one passage each, or conversation windows: consecutive messages of the same chat, closed after a silence, the way the conversation reads.

**Words.** SQLite FTS5 with BM25 and accents folded. Every term is quoted and the terms are OR-ed, so plain questions work; quoted phrases stay phrases. A term found in more than 15% of the passages ("the", "how") is dropped from the query, measured on the index itself, so this works in any language without a stopword list.

**Meaning.** The passage is embedded with its title and heading path in front. Vectors are float16 blobs in the same SQLite file, keyed by the hash of the embedded text: a passage whose text did not change is never embedded again, even when its file is re-indexed. Searching is a dot product against every vector, in blocks, filtered by source and time.

**Fusion.** Each list's scores become standard scores (z-scores) over what it returned, then are combined: `alpha` for meaning (and live sources), `1 - alpha` for words. A passage missing from a list gets that list's lowest score. At most two passages per document come back, so one long file does not fill the page.

**Live sources.** A service that already searches its own data (another index, a vector store, a memory system) is asked at query time and its list is fused in, weighted like meaning unless it sets its own `weight`. A live source whose scores are on the same scale as ours (cosines from the same embedding model, or BM25) should set `join = "semantic"` or `join = "keyword"`: its hits then join that list and compete on their raw scores. On a list of its own, even a weak answer gets the top standard score of its list; on a personal index with a chat archive as a live source, joining kept hit@1 where a list of its own cost 0.09. One that fails is a warning; the search goes on with the others.

## Sources

```toml
[[sources]]
name = "notes"                       # the first part of every ref
kind = "folder"
path = "~/notes"
include = ["**/*.md", "**/*.txt"]    # the default
exclude = ["archive/**"]
max_age_days = 3                     # optional: only files changed lately (daily logs)
embed = false                        # optional: search it by words only; its passages are never embedded

[[sources]]
name = "tickets"
kind = "jsonl"
path = "exports/*.jsonl"             # a file or a glob
id = "id"
text = "{subject}\n{body}"           # a field, a dotted path, or a template
title = "subject"
time = "created_at"                  # epoch seconds or milliseconds, or ISO 8601
uri = "https://tickets.example.com/{id}"

[[sources]]
name = "chat"
kind = "sqlite"
path = "chat.db"
query = "SELECT id, body AS text, sender AS title, sent_at AS time, chat FROM messages"
window = { group = "chat", gap = 1200, max_records = 15, max_chars = 1000 }

[[sources]]
name = "wiki"
kind = "http"                        # live: POST {"query", "k", "since", "until"} -> {"results": [...]}
url = "http://127.0.0.1:8080/search"
open_url = "http://127.0.0.1:8080/doc"
join = "semantic"                    # optional: its scores are cosines from our model, so they join ours
# weight = 0.6                       # or a list of its own, with this weight (default: alpha)

[[sources]]
name = "memory"
kind = "python"
module = "plugins/memory.py"         # a class with scan + load (indexed) or search (live)
class = "Source"
```

A plugin is a class with `scan()` and `load(key)` for an indexed source, or `search(query, k, since, until)` and optionally `open(key)` for a live one:

```python
from ai_recall import Document, LiveSource


class Source(LiveSource):
    def search(self, query, k, since=None, until=None):
        hits = my_memory_system.search(query, limit=k)
        return [(Document(key=h.id, text=h.text, title=h.topic, time=h.created), h.score) for h in hits]
```

## Embedders

| kind | what | notes |
|---|---|---|
| `none` | words only | the default |
| `openai` | any OpenAI-compatible `/v1/embeddings`: Ollama, LM Studio, vLLM, llama.cpp, OpenAI | `api_key_env` names the variable with the key |
| `sentence-transformers` | a local model | `pip install ai-recall[local]`; `device = "cuda"` |
| `recorded` | vectors replayed from an `.npz` file | tests and CI without a model; `AI_RECALL_RECORD=1` records misses through `record_with` |

Models trained with instructions take `query_prefix` and `passage_prefix` (e5: `"query: "`, `"passage: "`). Changing the embedder makes every vector again on the next sync.

## MCP tools

| tool | what |
|---|---|
| `search` | `query`, and optionally `k`, `sources`, `since`, `until` (dates, or `7d`, `12h`), `mode`. Returns the best passages with their refs. |
| `open` | `ref`, `context`: the passage behind a ref with its neighbors, or a whole document. |
| `list_sources` | the sources, how many documents each has, and when each was indexed. |

The server's instructions ask the agent to cite the ref of every hit it uses, to say when nothing relevant came back, and to search again with synonyms or the expanded acronym when a search comes back thin; the [agent eval](#an-agent-on-top) measures what they are worth. None of the tools writes.

Some clients, Claude Code among them, give the model the structured result of a tool rather than its text, so the structured results carry refs and never a path or an address on this machine.

## Evals

```sh
ai-recall eval questions.jsonl                                   # keyword, semantic and hybrid
ai-recall eval questions.jsonl --fusion zscore,convex,rrf --alpha 0.5,0.7   # sweep the fusion
ai-recall eval questions.jsonl --gate hit@3=0.9 --gate keyword.mrr=0.6   # fail CI below these
```

A questions file is JSON Lines:

```json
{"id": "rotate-keys", "q": "how often do we change the API keys", "relevant": ["docs:security.md#L3-L9"], "tags": ["paraphrase"]}
{"id": "vendor", "q": "who supplies the badges", "contains": ["Acme Badges"], "tags": ["name"]}
```

A hit counts when it falls inside a `relevant` ref (a whole document, or overlapping its lines) or contains one of `contains`.

## Configuration

```toml
index = ".recall/index.db"   # relative to this file

[search]
alpha = 0.6                  # weight of meaning in the fusion; words get 1 - alpha
fusion = "zscore"            # or "convex" (min-max) or "rrf"
per_doc = 2                  # passages per document in one answer
common_share = 0.15          # drop query terms found in more than this share of passages
max_chars = 1200             # passage size
```

The file is found by `--config`, then `$AI_RECALL_CONFIG`, then `recall.toml` in the working folder or any folder above it.

## Limits

- Brute force over every vector is fast up to a few hundred thousand passages; past a few million, an approximate index would pay off.
- Each process holds the vectors in memory (float16: 2 KB per passage at 1,024 dimensions). Every MCP client session starts its own server.
- No reranker yet: a cross-encoder over the top 30 would likely lift hit@1, at a cost per query.

## License

MIT
