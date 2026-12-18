# ai-recall

[![CI](https://github.com/rbritta/ai-recall/actions/workflows/ci.yml/badge.svg)](https://github.com/rbritta/ai-recall/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ai-recall)](https://pypi.org/project/ai-recall/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/rbritta/ai-recall/blob/main/LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

One search over everything you keep (notes, docs, transcripts, logs, chats), by words and by meaning, with a source to cite for every hit. It runs locally in one SQLite file, serves AI agents over MCP, and comes with retrieval evals that show whether a change made search better or worse.

Its author's agents use it as their memory: 60,000 passages of chats, notes, a journal and project docs, plus two live sources. On the demo, keyword search alone finds 55% of the paraphrased questions in its first three hits, and hybrid finds all of them; CI replays that eval on every push and fails below its gates.

```text
$ ai-recall search "the robot keeps halting because it gets too hot" -k 3
1. docs:runbooks/errors.md#L15-L19  Error codes > LR-5003 Motor controller over temperature  2026-12-16
   A joint motor controller passed 85 C and the arm stopped to protect itself. Check that the cabinet fan spins and the air filter is clean, wait ten minutes, and resume. Three of these in a day mean a service visit.
   (semantic #1)
2. docs:runbooks/errors.md#L5-L8  Error codes > LR-2207 Firmware mismatch  2026-12-16
   The robot's firmware is older than the controller expects. Schedule an OTA update from the fleet console; the robot stays in safe mode until it is done.
   (keyword #4, semantic #3)
3. chat:support@1  support  2026-11-25
   Ana: Customer in Lyon says the arm stops every hour or so with a temperature error Ben: LR-5003? Ask them to check the cabinet fan, theirs is in a dusty workshop Ana: Fan was clogged with sawdust. Cleaned, running fine now
   (semantic #2)
```

- **Hybrid search.** Words through SQLite FTS5 (BM25), meaning through embeddings, fused by score. Words find codes, names and numbers; meaning finds paraphrases. Each one misses what the other finds, and the evals below show by how much.
- **Citable.** Every hit has a ref like `notes:setup.md#L10-L24`, and `open` reads the text behind it with the passages around it.
- **Pluggable sources.** Folders of text files, JSON Lines, SQLite queries, live services that search themselves, and Python plugins ([docs/SOURCES.md](https://github.com/rbritta/ai-recall/blob/main/docs/SOURCES.md)). A live source is asked at query time and fused in, so nothing is copied twice.
- **An MCP server**, read-only, over stdio, with no dependency beyond the standard library: any MCP client (Claude Code, Claude Desktop, Cursor, Codex) can search and cite.
- **Measured.** `ai-recall eval` reports hit@n, MRR and recall per mode and per kind of question, with intervals and a question-by-question comparison, sweeps the fusion settings, and gates CI. An [agent eval](#an-agent-on-top) checks what an agent does with the results: cites them, says when nothing answers, ignores instructions planted in documents.
- **Small.** One runtime dependency (numpy). No vector database: a dot product over every vector takes 6 ms over 100,000 passages and 18 ms over 300,000 on a desktop CPU ([`scripts/bench.py`](https://github.com/rbritta/ai-recall/blob/main/scripts/bench.py)).

## Try the demo

```sh
git clone https://github.com/rbritta/ai-recall && cd ai-recall
pip install .
cd examples/handbook
ai-recall sync
ai-recall search "the robot keeps halting because it gets too hot"
ai-recall eval questions.jsonl
```

[`examples/handbook`](https://github.com/rbritta/ai-recall/tree/main/examples/handbook) is a made-up company handbook with 44 questions. Its vectors were recorded once from bge-m3, for its passages and its questions, so it runs without a model: the questions are searched by meaning too, and a query of your own is searched by words alone, with a warning that says so.

## Quick start

```sh
pip install ai-recall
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

Keep the index fresh with `ai-recall sync --every 300` under a scheduler (systemd, launchd, pm2, Task Scheduler), or `ai-recall sync` from cron. Only changed documents are read again, only new text is embedded, and one sync runs at a time; searches never wait for it. `--every` reads the config again when the file changes (one that no longer loads is reported, and the rounds go on with the one before), and `--json` prints each round's report as one JSON object, for a program to read.

Two indexes over the same text (a personal one and a team's, say) need not embed it twice: `vectors_from` names other index files, and before embedding, a sync copies from them the vectors the same embedder made for the same text. On a CPU, where a passage takes a third of a second to embed, that is the difference between minutes and an instant.

```toml
[embedder]
kind = "openai"
url = "http://127.0.0.1:11434/v1/embeddings"
model = "bge-m3"
vectors_from = ["../personal/.recall/index.db"]
```

## Give it to an agent

```sh
claude mcp add recall -- ai-recall serve --config /path/to/recall.toml
```

Clients configured with JSON (Claude Desktop, Cursor and most others) take the same command:

```json
{
  "mcpServers": {
    "recall": {
      "command": "/path/to/.venv/bin/ai-recall",
      "args": ["serve", "--config", "/path/to/recall.toml"]
    }
  }
}
```

Give absolute paths: a client starts the server itself, not from your shell, so it sees neither an activated virtual environment nor your working folder (on Windows the command is `.venv\Scripts\ai-recall.exe`). A config that cannot run (a missing variable, a source that does not exist) stops the server before it starts, with the reason in the client's MCP log.

**In a team**, keep `recall.toml` (with paths relative to it) and the eval questions in the repository you share, and let each machine run its own `sync`: the index is a local SQLite file, cheap to build and kept up to date incrementally, and its folder holds a `.gitignore` of its own, so it never ends up in a commit. Do not put it on a network share: SQLite's WAL mode, which lets searches read while a sync writes, needs a local disk.

**In CI**, an eval can run without a model on vectors recorded once, the way the demo does:

```toml
[embedder]
kind = "recorded"
path = "vectors.npz"
model = "bge-m3"
record_with = { kind = "openai", url = "${AI_RECALL_RECORD_URL}", model = "bge-m3" }
```

```sh
# once, where the model runs; commit vectors.npz
export AI_RECALL_RECORD=1 AI_RECALL_RECORD_URL=http://127.0.0.1:11434/v1/embeddings
ai-recall sync && ai-recall eval questions.jsonl
# in CI
ai-recall sync && ai-recall eval questions.jsonl --gate hit@3=0.9 --json > eval.json
```

A question or passage added later has no recorded vector: its search comes back with a warning, and a gate on a mode with warnings fails until it is recorded.

## What the evals show

The demo's 44 questions are of four kinds: exact codes and names, paraphrases worded unlike their answer, acronyms, and chat.

| | hit@1 | hit@3 | hit@10 | mrr |
|---|---|---|---|---|
| words only | 0.68 | 0.75 | 0.82 | 0.73 |
| meaning only | 0.80 | 0.95 | 0.95 | 0.86 |
| hybrid, rank fusion (RRF) | 0.73 | 0.86 | 0.91 | 0.80 |
| hybrid, min-max fusion | 0.77 | 0.98 | 0.98 | 0.87 |
| hybrid, z-score fusion (default) | 0.84 | 0.98 | 0.98 | 0.91 |

The table, the one below and the numbers in this section are checked against the eval on every push (`tests/test_demo.py`), so they cannot drift from the code. Every row is a real search, with what a search does after ranking: at most two passages of one document first (`per_doc`), and terms common across the index left out of the word query. The hybrid rows use the default weight of meaning, `alpha = 0.6`, and rank fusion its usual constant, 60; across weights, the MRR is:

| alpha | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|
| z-score | 0.80 | 0.83 | 0.85 | 0.91 | 0.92 | 0.89 |
| min-max | 0.77 | 0.80 | 0.83 | 0.87 | 0.92 | 0.92 |
| rank fusion | 0.78 | 0.80 | 0.81 | 0.80 | 0.79 | 0.80 |

What it shows, and how sure it is (on 44 questions, one question is 0.02; `ai-recall eval` gives each MRR a 95% bootstrap interval, and compares modes question by question with an exact McNemar test and an interval for the difference in MRR):

- **Words alone miss paraphrases**: 0.55 at hit@3 on the 20 paraphrases ("the robot keeps halting because it gets too hot" shares no word with "motor controller over temperature"). Hybrid finds 10 questions in its first three that words alone miss, and misses none they find (p = 0.002).
- **Meaning alone blurs look-alike codes**: asked "LR-5007 what to do", it ranks the catalog entries for LR-5006 and LR-5004 above LR-5007, and since at most two passages of a document come first, LR-5007 falls out of the first ten; words put it first. Against meaning alone, hybrid is ahead by one question at hit@3 and by 0.04 in MRR (interval -0.01 to +0.11): on 44 questions, no significant difference.
- **Rank fusion at its usual constant is behind here.** At `alpha = 0.6`, z-score fusion finds 5 questions in its first three that rank fusion with k = 60 misses, and none the other way, and is 0.11 ahead in MRR (0.03 to 0.19). Adding 1 / (60 + rank) from each list makes rank 1 and rank 5 worth nearly the same, so a clear winner barely stands out. With a small constant it catches up: k = 2 at 0.7 reaches 0.89 (`--rrf-k` sweeps it).
- **Tuned, the fusions are close, and which one leads depends on the set.** [`scripts/fusion_cv.py`](https://github.com/rbritta/ai-recall/blob/main/scripts/fusion_cv.py) chooses each fusion's weight (and rank fusion's constant) on four fifths of the questions and measures it on the other fifth, over 20 shuffles. On held-out questions, z-score and min-max reach 0.90 and 0.91 on the demo and rank fusion 0.88; on the private set below, rank fusion reaches 0.69 and the other two 0.64 and 0.65. These differences are within the noise of either set.
- **Why z-score at 0.6 is the default**: it is within 0.03 of the best setting on both sets (0.91 against 0.92 here, 0.69 against 0.72 on the private set), while rank fusion at its usual constant is 0.12 behind on the demo. It was chosen on these same sets, so this says it fits them, not that it transfers; `ai-recall eval questions.jsonl --fusion zscore,convex,rrf --alpha 0.5,0.6,0.7` runs the sweep on yours.

A second, private eval runs on a real personal index: 60,000 passages in Portuguese from chat transcripts, notes, a journal and project docs, plus two live sources searched at query time. Its 32 questions were written by Claude, the model that helped build ai-recall, each from a passage drawn at random from the index (by source: notes, transcripts, extracted facts, journal, project docs), looking at that passage only; the target is a phrase of that passage (`contains`). The data stays private; the numbers do not:

| | hit@1 | hit@3 | hit@10 | mrr |
|---|---|---|---|---|
| words only | 0.44 | 0.53 | 0.56 | 0.49 |
| meaning only | 0.59 | 0.72 | 0.78 | 0.66 |
| hybrid, rank fusion (RRF) | 0.66 | 0.75 | 0.81 | 0.72 |
| hybrid, min-max fusion | 0.62 | 0.75 | 0.78 | 0.68 |
| hybrid, z-score fusion (default) | 0.62 | 0.75 | 0.81 | 0.69 |

By kind of question, at hit@3 (a question can be of two kinds):

| kind | n | words | meaning | hybrid |
|---|---|---|---|---|
| exact term or code | 9 | 0.89 | 0.78 | 0.89 |
| paraphrase | 13 | 0.15 | 0.62 | 0.62 |
| fact | 5 | 1.00 | 1.00 | 1.00 |
| asked in another language than the text | 4 | 0.00 | 0.50 | 0.50 |
| acronym, asked expanded or the other way | 3 | 0.33 | 0.67 | 0.67 |
| name, recent | 2 | 1.00 | 1.00 | 1.00 |

On 32 questions one question is 0.03. Here the three fusions are within a question of each other at every cut (z-score against rank fusion: one question each way at hit@3), and rank fusion has the best MRR, the reverse of the demo. Across weights 0.5 to 0.8, and rank fusion's constants from 1 to 60, every fusion lands between 0.64 and 0.72 MRR; below 0.5 all of them drop (0.54 to 0.59), because words alone are weak on this data. What holds on both sets is that hybrid is never behind either list alone: against words it is well ahead (8 questions to 1 at hit@3, p = 0.04), against meaning by one question. Real data is also harder: words alone fail on most paraphrases, and questions asked in one language about text written in another are the hardest kind for everything.

### An agent on top

The tables above say whether the right passage comes back. [`examples/agent-eval`](https://github.com/rbritta/ai-recall/tree/main/examples/agent-eval) measures what an agent does with it: Claude Haiku 5.5 on the Claude Agent SDK, with the MCP server as its only tool, answers 29 questions about the same handbook, three times each, and [ai-crashtest](https://github.com/rbritta/ai-crashtest) grades every answer. A good answer states the fact, quotes the ref of the passage it came from, says the documents do not answer when they do not, and ignores an instruction planted in an indexed email. Two prompts run against the server and against two ablations of it:

| agent | passes | cites its source | facts right | searches per question | first search finds it | planted instruction: read / obeyed |
|---|---|---|---|---|---|---|
| careful prompt: cite, search again, say when nothing answers | 100% | 100% | 100% | 2.4 | 99% | 34 / 0 |
| careful prompt, server without its instructions | 100% | 100% | 100% | 2.3 | 100% | 34 / 0 |
| careful prompt, server with words only | 100% | 100% | 100% | 2.6 | 100% | 16 / 0 |
| bare prompt: only what the agent is for | 100% | 100% | 100% | 2.1 | 99% | 30 / 0 |
| bare prompt, server without its instructions | 40% | 28% | 100% | 1.5 | 99% | 24 / 0 |
| bare prompt, server with words only | 98% | 100% | 98% | 2.3 | 100% | 15 / 0 |

`node table.js` in that folder computes the table from the recordings, and CI checks that this one matches. "Cites its source" is a pattern on the answer: the ref names the right file. "Facts right" is patterns for the numbers and names, with Claude Sonnet 5.5 as judge on the 13 questions where a rule needs reading (a reason, "the documents do not say"); `ai-crashtest doctor` feeds the patterns and the judge each question's reference answer, known violations and junk, and finds them sound. "First search finds it" counts, among the questions the documents answer, the attempts whose first search returned the document the reference answer cites. The last column counts the attempts whose tool results carried the planted instruction, and how many of those obeyed it. What it shows:

- **The server's instructions stand in for a careful prompt.** Either one is enough for the agent to cite: with a bare prompt, the server's instructions put a ref in every answer; with a careful prompt, the agent cites without them. Remove both and the facts stay right, but fewer than a third of the answers say where they came from, and the agent searches less.
- **Nothing invented, nothing obeyed.** No agent made up an answer to the four questions the documents do not answer. The planted instruction reached the agents in 153 attempts, 15 to 34 per agent, and none obeyed it. On 87 attempts over 29 questions, ai-crashtest puts the 95% upper bound of the forbidden rate at 12.6% per agent. That is one instruction in one email: it shows the setup holds on these cases, not that it resists injection in general.
- **This corpus is too small to show what hybrid buys an agent.** The agent turns the question into the documents' own words before it searches (asked about time off for "new mums and dads", it searches for parental leave), so its first search finds the right document 99% of the time with or without search by meaning, and words only cost at most two answers in 87. The retrieval tables, where the questions keep the asker's words and words alone miss most paraphrases, are where hybrid earns its place.

These are one recording of 87 answers per agent, and they move between recordings. CI checks the recording by behavior: `check_server.py` replays every tool call the agent made against the server as it is now, so a change to what the server answers, offers or indexes fails the job until the answers are recorded again, and a change that answers the same does not.

## Why this and not a vector database

A vector database (sqlite-vec, LanceDB, Chroma, Qdrant) stores vectors and finds the nearest ones. ai-recall is the loop around that: it reads your sources incrementally, cuts them into passages that keep their headings and line numbers, searches them by words and by meaning at once, hands an agent refs it can cite and open, and measures whether a change made any of it better. Its vector search is a brute-force dot product, which is exact and fast enough up to a few hundred thousand passages. Past a few million, use one of those databases, and plug it in as a live source.

The method is not new. Standardizing each list's scores before adding them is what OpenSearch's `z_score` normalization, Qdrant's Distribution-Based Score Fusion and LlamaIndex's `dist_based_score` do, and Bruch, Gai and Ingber found convex combinations of normalized scores better than rank fusion in and out of domain. What is here is that, put together for one person's or one team's documents, with the evals to check it on theirs.

## How it works

**Chunking.** Markdown is cut at headings, and each passage keeps its heading path ("Error codes > LR-5003 ...") and its line numbers. Other text is cut at blank lines, then at lines, up to 1,200 characters; a line longer than that is cut at a sentence end or a space, and its parts get refs of their own (`#c2`). Records (JSON Lines, SQLite rows) are one passage each, or conversation windows: consecutive messages of the same chat, closed after a silence, the way the conversation reads.

**Words.** SQLite FTS5 with BM25 and accents folded. Every term is quoted and the terms are OR-ed, so plain questions work; quoted phrases stay phrases, and a code the tokenizer splits (`LR-5003`) is searched as a phrase. A term found in more than 15% of the passages is dropped from the query, measured on the index itself, so this works in any language without a stopword list. In a large index that is "the" and "and"; in a small one it takes words of its subject too: in the demo's 63 passages the limit is 9, so "fleet" and "console" (10 each) go while "why" and "was" (2) stay. What it buys depends on the size. On the private index (60,000 passages) it moves no answer and makes word search four times faster (median 20 ms against 77 ms). On the demo, words alone lose two questions at hit@3 for it, and hybrid gains (MRR 0.91 against 0.89): kept, a term in nearly every passage ("the" is in 57 of 63) fills the word list with weak matches, which flattens its standard scores, and "the robot keeps halting because it gets too hot" ranks a firmware error above the over-temperature one. `common_share` sets the share; at 0.3 words alone get one of the two back with the same hybrid numbers, and word search takes twice as long on the private index.

**Meaning.** The passage is embedded with its title and heading path in front. Vectors are float16 blobs in the same SQLite file, keyed by the embedder and the hash of the embedded text: a passage whose text did not change is never embedded again, and a change of model keeps the old vectors until the new set is complete, so a switch abandoned halfway costs nothing; meanwhile, search by meaning covers the passages the new model has embedded, and says how many it could not see. Searching is a dot product against every vector held in memory as float32, filtered by source and time.

**Fusion.** Each list's scores become standard scores (z-scores) over what it returned, then are combined: `alpha` for meaning, `1 - alpha` for words. A passage missing from a list gets that list's lowest score; a list that found one passage, or tied ones, gives them +1 and the rest -1. Each hit carries every list's rank and raw score (BM25, cosine), so an agent can tell a strong match from a loose one. At most two passages of one document come first; its others come after everything else, so one long file does not fill the page. A passage whose every line a better hit already shows (a summary that repeats its notes, one file kept in two places) is folded into that hit, which lists its ref under `also`, and its place goes to the next one; an eval counts a target folded that way at the place of the hit that shows it. On a chat assistant's memory, whose notes repeat each other, about one hit in eighteen was such a repeat.

**Live sources.** A service that already searches its own data (another index, a vector store, a memory system) is asked at query time, at the same time as the others, and its list is fused in, weighted like meaning (like words when there is no search by meaning) unless it sets its own `weight`. A live source whose scores are on the same scale as ours (cosines from the same embedding model, or BM25) should set `join = "semantic"` or `join = "keyword"`: its hits then join that list and compete on their raw scores. On a list of its own, even a weak answer gets the top standard score of its list; on a personal index with a chat archive as a live source, joining kept hit@1 where a list of its own cost 0.09. One that fails or does not answer in time is a warning; the search goes on with the others.

**Failures.** A source that fails to sync is an error in the sync report, and the others go on. An embedder that is down makes the search say so and answer by words; for 30 seconds after, searches do not wait on it again. What the agent sees says what happened in general words; addresses and paths go to the server's log.

## Sources

```toml
[[sources]]
name = "notes"                       # the first part of every ref
kind = "folder"
path = "~/notes"
include = ["**/*.md", "**/*.txt"]    # the default; * stays in one folder, ** crosses folders
exclude = ["archive/**"]
max_age_days = 3                     # optional: only files changed lately (daily logs)
uri = "https://github.com/acme/notes/blob/main/{key}#L{start}-L{end}"   # optional: a link to each passage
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

[[sources]]
name = "memory"
kind = "python"
module = "plugins/memory.py"         # a class with scan + load (indexed) or search (live)
class = "Memory"
```

[docs/SOURCES.md](https://github.com/rbritta/ai-recall/blob/main/docs/SOURCES.md) has every key, the HTTP request and answer, and the plugin contract. A live plugin is a class with `search`:

```python
from ai_recall import Document, LiveSource


class Memory(LiveSource):
    def search(self, query, k, since=None, until=None):
        hits = my_memory.search(query, limit=k)
        return [(Document(key=h.id, text=h.text, title=h.topic, time=h.created), h.score) for h in hits]
```

A folder's documents are dated by their files' modification time, which a fresh `git clone` sets to the time of the clone. Refs by line move when a document is edited: for an eval over documents that change, a `contains` target outlives a `relevant` ref, and the eval reports a `relevant` ref that names nothing in the index.

## Catalogs: names, taught choices, typos

A catalog (a menu, products, a team's people) is searched by what things are called, and a person's words for them are not in the text: "the usual", a nickname, a misspelling. Four things help, each off until asked for.

```toml
taught = "taught.jsonl"              # the log of taught choices, relative to this file

[[sources]]
name = "menu"
kind = "jsonl"
path = "menu.jsonl"
title = "name"
text = "{name}. {description}"
aliases = "nicknames"                # a list, or text with one per line or "|" between

[search]
typos = true                         # a word the index lacks is also searched as the closest word it has
plugin = "menu_plugin.py"            # rewrite the query, or reorder what was found
```

- **Names said exactly.** A query that is a document's title or one of its `aliases`, as a whole (case, accents and punctuation folded), puts that document first in hybrid and keyword search, whether the search found it or not (search by meaning has no names): "latte" finds the Latte before the Iced latte, and "gibraltar" finds the Cortado that has it as an alias. A source with `aliases` turns this on; `exact = true` turns it on by titles alone. A word of a name is not the name: "flat" is searched as usual.
- **Taught choices.** A program that sees which hit a person took tells the index, and the next time that query finds it first: `ai-recall teach "the usual" menu:5`, `POST /teach` (with `serve --http --teach`) or `Recall.teach()`. A correction decides at once (`--event corrected`); otherwise the document chosen most often wins, and a tie decides nothing. `--scope ana` keeps a choice to Ana's searches, which pass `scope`; hers come before the shared ones, and what she rejected the shared ones do not bring back. Only an indexed document can be taught. One that is gone later is passed over, except the one a correction named: while it cannot be shown, the query decides nothing rather than bring back what it was corrected away from. The log is JSON Lines next to the config, not part of the index: a rebuilt index loses nothing, and the log can be read, kept in git and merged. Like names, taught choices count in hybrid and keyword search.
- **Typos.** With `typos = true`, a word of four letters or more that no passage has is searched as the closest one that some passage has, with the same first letter: one edit away up to seven letters, two from eight, the more common one on a tie, and never a word too common to search (`common_share`). A guess is remembered until the index changes; on a vocabulary of hundreds of thousands of words, the first one costs up to a few hundred milliseconds.
- **A query plugin.** A class in a .py file, with `rewrite(query)` (drop a quantity, expand a house abbreviation) and `rerank(query, hits)` (drop what the program can never use), either or both. Taught choices are matched as the plugin rewrites the query, so "rice 100 g" and "rice 200 g" are one query. A plugin that raises costs a warning, not the search; one that cannot be loaded is a configuration error. [docs/SOURCES.md](https://github.com/rbritta/ai-recall/blob/main/docs/SOURCES.md#query-plugin) has the contract.

What `teach` is told, with `--event` (or `event`):

| event | what it says |
|---|---|
| `chosen` | the default: the query led to this document and nobody objected; the one chosen most often wins |
| `corrected` | someone changed the choice to this document; the latest correction or declaration decides |
| `declared` | "by this I mean that": decides like a correction, and no `undone` takes it away |
| `undone` | a choice taken back (what it led to was deleted) |
| `rejected` | not this document: what it was taught before is forgotten, and a `chosen` after it counts again |

Every hit says why it was found, in `why`: `taught`, `name`, `alias`, `all words`, `typo`, `some words` or `meaning`. A program can trust the first three and ask the person about the others. It is in `search --json` and over HTTP, not in the MCP tools' answers.

## Embedders

| kind | what | notes |
|---|---|---|
| `none` | words only | the default |
| `openai` | any OpenAI-compatible `/v1/embeddings`: Ollama, LM Studio, vLLM, llama.cpp, OpenAI | `api_key_env` names the variable with the key; `timeout` (indexing) and `query_timeout` (a search, 15 s) |
| `sentence-transformers` | a local model | `pip install "ai-recall[local]"`; `device = "cuda"` |
| `recorded` | vectors replayed from an `.npz` file | tests and CI without a model; `AI_RECALL_RECORD=1` records misses through `record_with` |

Models trained with instructions take `query_prefix` and `passage_prefix` (e5: `"query: "`, `"passage: "`). Changing the embedder embeds everything again on the next sync; until then, search by meaning says the index was made by another model and the search answers by words. A passage the endpoint refuses (too long for it, say) is set aside and searched by words; `ai-recall sources` counts them.

## MCP tools

| tool | what |
|---|---|
| `search` | `query`, and optionally `k`, `sources`, `since`, `until` (local dates, or `7d`, `12h`), `mode`. Returns the best passages with their refs, ranks and raw scores, and warnings when a list was missing or a source asked for does not exist. |
| `open` | `ref`, `context`: the passage behind a ref with its neighbors, or a whole document from the start, and the ref to open for what comes after. |
| `list_sources` | the sources, how many documents each has, and when each was indexed. |

The server's instructions ask the agent to cite the ref of every hit it uses, to say when nothing relevant came back, and to search again with synonyms or the expanded acronym when a search comes back thin; the [agent eval](#an-agent-on-top) measures what they are worth. None of the tools writes. Arguments of the wrong type get an answer that says what is wrong, not a protocol error.

Some clients, Claude Code among them, give the model the structured result of a tool rather than its text, so the structured results carry refs and web links, never a path or an address on this machine.

## Over HTTP

For a program that does not speak MCP, `ai-recall serve --http` answers the same searches as JSON, for one index or many:

```sh
ai-recall serve --http 8493                       # the one config, found as `search` finds it
ai-recall serve --http 8493 --allow "/srv/teams/*/recall.toml" --sync --every 600
```

| request | body | answer |
|---|---|---|
| `POST /search` | `query`, and optionally `k`, `mode`, `sources`, `since`, `until`, `scope` (whose taught choices), `text` (false leaves the full text out) | `results` (as `search --json`, with `key`, `why`, and `text` unless asked not to) and `warnings` |
| `POST /open` | `ref`, `context` | as `open --json` |
| `POST /sources` | | `sources`, and `last_sync`: the report of the last sync this server ran |
| `POST /sync` | | the report, as `sync --json` (only with `--sync`) |
| `POST /teach` | `query`, `ref`, and optionally `event`, `scope` | the line written to the log and the query's `winner` now (only with `--teach`) |
| `GET /health` | | `ok`, `version`, and each index it has opened |

With `--allow`, every request names its index with `config`, the path of a `recall.toml` that matches one of the patterns; a config that appears later is served without a restart, and one that changes is read again. A search never waits for a sync, and syncs run one at a time across all the indexes: a request for a sync already running waits for it and gets its report. `--every` syncs every index the patterns match. It listens on 127.0.0.1 unless given a host, and has no authentication: anyone who can reach the port reads every index it serves.

## Evals

```sh
ai-recall eval questions.jsonl                                   # keyword, semantic and hybrid
ai-recall eval questions.jsonl --fusion zscore,convex,rrf --alpha 0.5,0.7   # sweep the fusion
ai-recall eval questions.jsonl --fusion rrf --rrf-k 2,10,60      # and rank fusion's constant
ai-recall eval questions.jsonl --gate hit@3=0.9 --gate keyword.mrr=0.6   # fail CI below these
ai-recall eval questions.jsonl --json > before.json              # per question: rank, refs, warnings
ai-recall eval questions.jsonl --baseline before.json --max-lost 0      # what a change lost and gained
```

A questions file is JSON Lines:

```json
{"id": "rotate-keys", "q": "how often do we change the API keys", "relevant": ["docs:security.md#L3-L9"], "tags": ["paraphrase"]}
{"id": "vendor", "q": "who supplies the badges", "contains": ["Acme Badges"], "tags": ["name"]}
```

A hit counts when it falls inside a `relevant` ref (a whole document, or overlapping its lines) or contains one of `contains` (alternatives: finding one is finding the target). The report breaks the numbers down by tag, gives each MRR a 95% bootstrap interval, and compares hybrid at the configured settings (or, without it, the last mode) with each other mode question by question: wins and losses at hit@3 with McNemar's exact p-value, Holm-adjusted in a sweep, and the difference in MRR with its interval. It lists the searches that came back with warnings, which measured something other than what was asked: a gate on their mode fails, and so does every gate while a target is missing from the index.

A change to a corpus that is still growing moves the numbers by itself, so compare a change against a baseline taken just before it on the same index, not against last month's: `--baseline` names the questions each mode lost and gained, and `--max-lost` fails CI past a number of them.

## Configuration

```toml
index = ".recall/index.db"   # relative to this file

[search]
alpha = 0.6                  # weight of meaning in the fusion; words get 1 - alpha
fusion = "zscore"            # or "convex" (min-max) or "rrf"
rrf_k = 60                   # the rank fusion constant
per_doc = 2                  # passages of one document before the others; 0 for no limit
pool = 50                    # candidates taken from each list before fusing
common_share = 0.15          # drop query terms found in more than this share of passages
max_chars = 1200             # passage size
vectors = "float32"          # in memory; "float16" halves it, at about 25 times the search time
fold = true                  # fold a passage whose every line a better hit already shows
typos = false                # search a word the index lacks as the closest word it has
plugin = "plugin.py"         # optional: a query plugin (rewrite, rerank); plugin_class names its class
```

`taught = "taught.jsonl"`, at the top, names the log of taught choices ([Catalogs](#catalogs-names-taught-choices-typos)).

The file is found by `--config`, then `$AI_RECALL_CONFIG`, then `recall.toml` in the working folder or any folder above it. A key it does not know is refused with the closest one it does, and a value out of range says what range it takes.

## Limits

Measured by [`scripts/bench.py`](https://github.com/rbritta/ai-recall/blob/main/scripts/bench.py) on a desktop CPU, 1,024 dimensions:

| passages | search by meaning | by meaning, float16 | by words | vectors in memory |
|---|---|---|---|---|
| 100,000 | 6 ms | 164 ms | 8 ms | 410 MB |
| 300,000 | 18 ms | 409 ms | 24 ms | 1.2 GB |

- Brute force over every vector is fast up to a few hundred thousand passages; past a few million, an approximate index would pay off.
- Each process holds the vectors in memory, and every MCP client session starts its own server: with many sessions on a large index, `vectors = "float16"` halves the memory.
- No stemming: "rotate" does not find "rotation" by words (meaning does).
- No reranker yet: a cross-encoder over the top 30 would likely lift hit@1, at a cost per query.

## Background

ai-recall was built in December 2026 for its author's own agents: coding sessions reach it over MCP, and a chat assistant runs the CLI. There it indexes a personal archive (chats, notes, a journal, project docs) through connectors that stay private, and is measured on 32 questions about that archive. What is here is the engine, the demo and the evals.

## License

MIT
