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

## Style

English everywhere: code, comments, docs, commit messages. Say why in comments, not what. One change per pull request, with its tests.
