# Instructions for AI agents working on ai-recall

- Read `README.md` (what it does, how it works) and `src/ai_recall/engine.py` (the four calls: sync, search, open, list_sources) first.
- Run `pytest`, `ruff check .`, `ruff format --check .` and `python scripts/check_public.py` before you say a change is done.
- Tests never call a model or the network: use `FakeEmbedder` and the `stub` fixture from `tests/conftest.py`.
- A change that moves a number in the README's eval tables updates the README in the same commit; CI replays the demo eval.
- A change to `src/ai_recall` invalidates the agent eval's recordings (`examples/agent-eval`): recording them again calls Claude, so ask before you do it, and say in the pull request that they need recording.
- The MCP tools only read. Indexing is `ai-recall sync`, never a tool call.
- Everything in this repository is in English. No real names, paths or email addresses: the publication guard fails on them.
