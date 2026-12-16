# Changelog

## 0.1.0 (2026-12-16)

First release.

- **Hybrid search in one SQLite file**: SQLite FTS5 (BM25) for words and embeddings for meaning, fused by weighted standard scores (min-max and rank fusion, with its constant `rrf_k`, are options). Terms common across the index are dropped from the word query, measured on the index itself, so it works in any language. At most two passages of one document come first; its others come after everything else. Vectors are stored as float16 and held in memory as float32 (`vectors = "float16"` halves the memory). Folders are read in name order and equal scores keep the order of the passages, so a search ranks the same on every operating system.
- **Sources**: folders of text files (markdown cut at headings, with the heading path and line numbers; UTF-8, UTF-16 and Windows-1252; a link to each passage on a git host with `uri`), JSON Lines and SQLite queries (one record per document, or conversation windows), live sources over HTTP that search themselves, and Python plugins of either kind ([docs/SOURCES.md](docs/SOURCES.md)).
- **Every hit is citable**: `source:key#L10-L24`, and `open` reads the text behind a ref, with the passages around it.
- **Incremental sync**: only changed documents are read again and only new text is embedded; one sync runs at a time and searches never wait for it. A source that fails is an error in the report and the others go on; a file that cannot be read now keeps what was indexed, and a source that comes back empty keeps its documents until `sync --prune`. Vectors are kept per embedder, so a change of model keeps the old set until the new one is complete.
- **A search says what it could not look at**: an embedder that is down, passages without a vector yet, a source never synced, a live source that failed or did not answer in time. Each is a warning, and the search goes on with what it has. Every wait has a deadline, redirects are not followed, and nothing the server answers names a local path or address.
- **Embedders**: any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, OpenAI), sentence-transformers, or vectors recorded once and replayed without a model.
- **An MCP server** over stdio with `search`, `open` and `list_sources`: read-only, no dependency beyond the standard library, and it stops before the handshake when its configuration cannot run.
- **The configuration is checked**: an unknown key is refused with the closest known one, values by type and range, and the index folder gets its own `.gitignore`.
- **Retrieval evals**: hit@n, MRR and recall per mode and per tag, a 95% bootstrap interval for each MRR, comparisons question by question (exact McNemar, Holm-adjusted in a sweep, and the paired difference in MRR with its interval), sweeps over fusion, weight and `rrf_k`, `--baseline` to list the questions a change lost and gained, and gates for CI that fail on searches that came back with warnings or targets missing from the index. `scripts/fusion_cv.py` cross-validates the fusion settings.
- **An agent eval** (`examples/agent-eval`): Claude on the Claude Agent SDK answering through the MCP server, graded by ai-crashtest, under two prompts and two ablations of the server; CI replays the recorded answers and the tool calls behind them.
- **Releases** are built and published to PyPI by trusted publishing, with build provenance, only after all of CI passes on the tagged commit.

The repository was public a few hours before this release. An index made by an earlier commit is migrated in place on first use, keeping its vectors, and its documents are read again on the next sync.
