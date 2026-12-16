# The demo: a company handbook

A made-up robotics company's documents, searched by words and by meaning, with no model to install:

- [`docs/`](docs): the handbook (time off, expenses, security, remote work), runbooks (deploys, the database, firmware, error codes), product pages and meeting notes, in Markdown;
- [`chat.jsonl`](chat.jsonl): a support chat, read as conversation windows;
- [`questions.jsonl`](questions.jsonl): 44 questions, tagged by kind: 18 exact codes and names (8 of them error codes), 20 paraphrases worded unlike their answer, 4 acronyms and 2 chat questions;
- [`vectors.npz`](vectors.npz): the bge-m3 vectors of every passage and every question, recorded once.

```sh
pip install git+https://github.com/rbritta/ai-recall   # or `pip install .` from a clone
ai-recall sync
ai-recall search "the robot keeps halting because it gets too hot"
ai-recall search "LR-5007 what to do"
ai-recall open docs:runbooks/errors.md#L15-L19
ai-recall eval questions.jsonl
ai-recall eval questions.jsonl --fusion zscore,convex,rrf --alpha 0.4,0.6,0.8
```

Search by meaning answers the 44 questions, whose vectors are recorded. A query of your own has no recorded vector: it is searched by words alone, and the search says so in a warning. To search this folder by meaning with any query, point the embedder at a model of your own in `recall.toml`:

```toml
[embedder]
kind = "openai"
url = "http://127.0.0.1:11434/v1/embeddings"   # Ollama, after `ollama pull bge-m3`
model = "bge-m3"
```

The README's demo table is this eval, and CI checks that the two agree on every push. New passages or questions need new vectors: with `AI_RECALL_RECORD=1` and `AI_RECALL_RECORD_URL` pointing at an endpoint that serves bge-m3, `ai-recall sync` and `ai-recall eval questions.jsonl` record what is missing into `vectors.npz`.
