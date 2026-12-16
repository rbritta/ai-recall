# Contributing to ai-recall

Thanks for helping. Bug reports, fixes, new source kinds and new embedders are all welcome. For a large change, open an issue first so we can agree on the shape before you write the code.

## Set up

You need Python 3.11 or newer.

```sh
git clone https://github.com/rbritta/ai-recall.git
cd ai-recall
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # on Windows: .venv\Scripts\pip
```

## Run the checks

```sh
pytest                                  # everything, offline, in a few seconds
pytest --cov=ai_recall                  # with coverage
ruff check . && ruff format --check .   # lint and format, as CI runs them
python scripts/check_public.py          # the publication guard
```

The tests never call a model. Meaning is faked by a tiny concept embedder in `tests/conftest.py`, and the HTTP embedders and live sources are tested against a stub server on 127.0.0.1. They write only to temp folders.

## The demo eval

`examples/handbook` is a small company handbook with 44 questions. Its vectors were made once by bge-m3 and are replayed from `vectors.npz`, so CI checks the numbers in the README on every push. If you change chunking, fusion or the questions, run the eval and update the README in the same commit:

```sh
cd examples/handbook
ai-recall sync && ai-recall eval questions.jsonl
```

New passages or questions need new vectors: point `AI_RECALL_RECORD_URL` at an OpenAI-compatible endpoint serving bge-m3 (Ollama: `ollama pull bge-m3`, then `http://127.0.0.1:11434/v1/embeddings`) and run the same two commands with `AI_RECALL_RECORD=1`.

## The agent eval

`examples/agent-eval` replays recorded answers of an agent that uses the MCP server. The recordings are tied to what the server offers (its tools and instructions), the documents, the prompts and the model; and `check_server.py` replays every tool call the agent made against the server as it is now. A change that alters any of these, or any result the agent saw, fails the `agent-eval` job until the answers are recorded again; a refactor that answers the same does not. Recording calls Claude (a Claude Code login or `ANTHROPIC_API_KEY`) and needs an embeddings endpoint serving bge-m3; [its README](examples/agent-eval/README.md) has the steps. `node table.js` prints the README's agent table from the recordings, and CI checks that the README shows it.

## Style

English everywhere: code, comments, docs, commit messages. Say why in comments, not what. One change per pull request, with its tests.

By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md).
