# Changelog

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
