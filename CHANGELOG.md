# Changelog

## Unreleased

An index made by 0.1 is migrated in place on first use, keeping its vectors; its documents are read again on the next sync, because chunking changed.

Fixed:

- `open` served text from a source the configuration no longer names (until `sync --prune`), and `list_sources` announced it to the model.
- A source that failed to sync stopped every other one, and ended `sync --every`. Each source now fails alone, as an error in the report; two syncs on one index no longer collide (one waits for the other).
- Half an emoji in a document could take the MCP server down; a live source answering a non-finite score, an unreadable time or not a document sank the whole search; dates before 1970 failed on Windows.
- Search by meaning used vectors of a previous model after the embedder changed, and the old vectors were deleted before the new set existed. Vectors are now kept per embedder.
- A text the embedder refused stopped all embedding for good; an embedder that hung made every search wait its full timeout; an unset `${VAR}` in a URL was sent as text. The whole answer now has a deadline and a size cap.
- In z-score fusion, a list that found a single passage (the one passage with an exact code) gave it no weight.
- Folder patterns: `*` crossed folders in some patterns and not others; an upper-case extension was left out. `*` now stays in one folder and case is ignored.
- Record sources: a key changed when a second file matched the glob, a repeated key dropped a record, a BOM dropped the first one, and a JSON array (a Slack export) was read as nothing.
- A long line was cut in the middle of a word, with one ref for all its parts; line numbers moved after a form feed; a title could come from a code block.
- Stale index: a change of a record's time or link, of a source's settings, or a file that became unreadable left the old text searchable.
- The eval ignored the warnings of its searches, so with the embedder down "hybrid" measured words only; `#c` refs never counted.
- An eval sweep compared each row, question by question, with its last row instead of with the configured setting, and a gate without a mode was checked against the last row too.
- A sync that could not read a file now (locked by another process, a share that came back empty, a JSON Lines file not there) removed it from the index with its vectors. What cannot be read stays, as an error in the report; a source that finds nothing keeps its documents until `sync --prune`.
- `include` and `exclude` written as one string were read as a list of characters; `max_age_days` was measured once, so in `sync --every` old files never left; a record template rewrote `\n` inside the record's own text; a chat window could join two files; a heading ending in `#` (`C#`) lost it.
- A search answered "no results" when it could not look: passages without a vector yet, a source never synced, a mode that cannot search a source asked for by name, a failing word search, a query vector of another size. Each is now a warning, and fails an eval gate.
- A live source that never answered kept `ai-recall search` from exiting and piled up threads in the MCP server; `open` on a live source had no deadline, and its failure was a protocol error. The HTTP deadline now covers connecting and the headers, and redirects are not followed, so credentials never go to another host.
- `open` with wide context could leave out the passage its ref names; a key ending like a fragment (`#L10`) gave a ref that `open` could not read; links to local or private hosts (IPv6, `0.0.0.0`, intranet names) or with credentials reached the model; a Windows-1252 file was indexed with replacement characters.

Changed:

- Unknown keys anywhere in the configuration are refused with the closest known key, and values are range-checked.
- `per_doc` puts a document's extra passages after the others instead of dropping them.
- Rank fusion takes the lists' weights and a configurable `rrf_k`.
- A live source without a `weight` weighs like words when there is no search by meaning.
- Vectors are held in memory as float32 (about 25 times faster search); `vectors = "float16"` keeps the old footprint.
- The values of sources, windows and the embedder are checked like `[search]`; `serve` stops before the handshake when a folder or file is not there, or a path uses an unset variable.
- Eval: the phrases in `contains` are one target in recall@k; a question whose search fails is a row with a warning, not the end of the run; a target missing from the index fails the gates.
- MCP: arguments of the wrong type get a plain answer; errors and warnings say what happened in general words, details go to stderr; web links reach the model; `open` sends its text once and gives the next ref; hits carry each list's raw score; a plugin's print no longer corrupts the protocol; `serve` fails before the handshake when the configuration cannot run.

Added:

- The eval prints a 95% bootstrap interval for each MRR, compares modes question by question (McNemar), reports targets missing from the index, and fails gates on searches that came back with warnings; `--json` has the refs of every question.
- `scripts/bench.py`, and the measured numbers in the README.
- `docs/SOURCES.md`: every source kind, the HTTP contract and the plugin contract.
- The agent eval checks the server by behavior: it replays the recorded tool calls instead of fingerprinting the code.
- The release workflow publishes to PyPI by trusted publishing, and only after all of CI passes on the tagged commit.
- Eval: `--baseline` lists the questions each mode lost and gained since an earlier `--json`, and `--max-lost` gates on them; `--rrf-k` sweeps rank fusion's constant; comparisons give the difference in MRR with its interval, and Holm-adjusted p-values in a sweep.
- `scripts/fusion_cv.py`: nested cross-validation of the fusion settings, and the README's numbers from it.
- A folder source can link each file (`uri`, with `{key}`, `{start}` and `{end}`); the index folder gets its own `.gitignore`; `list_sources` says how many passages have no vector yet.
- CI counts branches in its coverage gate, and checks every number of the README's demo section.
- The agent eval's planted instruction now leads its email, so every search that returns it shows it to the agent, and no answer to any question may obey it; its table counts the attempts that read it, and how often the first search already returned the source of the answer.
- A test that leaves an index or a file open fails.

## 0.1.0

First release.

- Hybrid search in one SQLite file: SQLite FTS5 (BM25) for words, float16 vectors with a brute-force dot product for meaning, fused by weighted standard scores (min-max and rank fusion are options). Terms common across the index are dropped from the word query, measured on the index itself, so it works in any language.
- Sources: folders of text files (markdown cut at headings, with the heading path), JSON Lines and SQLite queries (one record per document, or conversation windows), live sources over HTTP that search themselves, and Python plugins of either kind.
- Every hit is citable: `source:key#L10-L24`, and `open` reads the text behind a ref, with the passages around it.
- Incremental sync: only changed documents are re-read, and only new text is embedded.
- Embedders: any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, OpenAI), sentence-transformers, or vectors recorded once and replayed without a model.
- An MCP server over stdio with `search`, `open` and `list_sources`, read-only, no dependency beyond the standard library. Its structured results carry refs, never a local path or address, since some clients give the model the structured result.
- Retrieval evals: hit@n, MRR and recall per mode and per tag, sweeps over fusion and weight, and gates for CI.
- An agent eval (`examples/agent-eval`): Claude on the Claude Agent SDK answering through the MCP server, graded by ai-crashtest, with two ablations of the server; CI replays the recorded answers.
