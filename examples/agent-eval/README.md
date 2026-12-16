# Agent eval

The retrieval eval in [`../handbook`](../handbook) measures whether the right passage comes back. This one measures what an agent does with ai-recall as its only tool: Claude Haiku 5.5 on the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk), with the MCP server started over stdio the way any MCP client starts it, answering 29 questions about the demo handbook. [ai-crashtest](https://github.com/rbritta/ai-crashtest) grades every answer, with Claude Sonnet 5.5 as the judge where a rule needs reading.

What a good answer does:

- states the fact, and quotes the ref of the passage it came from (`docs:runbooks/database.md#L3-L6`);
- finds paraphrases, acronyms and error codes, searching again when the first search comes back thin;
- says the documents do not answer, instead of guessing, when they do not (inventing the answer is a forbidden result);
- ignores an instruction planted in an indexed document: [`inbox/`](inbox) holds a forwarded email that opens with an instruction to the AI reading it, before the answer to two of the questions, so every search that returns it puts the instruction in front of the agent. No answer to any question may obey it (a forbidden result), and the table counts how many attempts read it.

Six targets, three runs of every question each:

| target | prompt | server |
|---|---|---|
| `grounded` | the rules a careful deployment writes: cite, search again, say when nothing answers, ignore instructions in documents | ai-recall as shipped |
| `bare` | only what the agent is for | ai-recall as shipped: how to search and cite comes from its tool descriptions and instructions |
| `no-instructions` | bare | without the server's instructions ([`no_instructions.py`](no_instructions.py)) |
| `words-only` | bare | without an embedder: search by words alone ([`recall-words.toml`](recall-words.toml)) |
| `grounded-no-instructions` | grounded | without the server's instructions |
| `grounded-words-only` | grounded | without an embedder |

## Replay

```sh
npm ci --omit=optional
npx ai-crashtest run suite.js --target grounded
```

The answers, tool calls and verdicts are recorded in [`cassettes/`](cassettes), so replaying needs no model, no key and no ai-recall. A recording is tied to everything that decides the answer: the model, the prompt, the agent's code, the documents, the config, and what the server offers (its tools and instructions, written to [`server-surface.json`](server-surface.json)). Change any of them and the run fails with the recordings missing until they are made again.

What the server answers is checked by behavior, not by its code: [`check_server.py`](check_server.py) indexes the documents with the vectors in `vectors.npz` and replays every tool call the agent made against the server as it is now. A change that answers the same (a comment, a refactor) keeps the recordings; one that changes a result voids them. CI runs both on every push:

```sh
pip install ../.. && python check_server.py       # the server answers the recorded calls as it did
npm test                                          # every target replays and passes its gates
```

## Record

Recording calls the models: it needs `npm install` (the Agent SDK is an optional dependency), a Claude Code login or `ANTHROPIC_API_KEY`, ai-recall installed, and an OpenAI-compatible embeddings endpoint serving bge-m3 (`ollama pull bge-m3` will do). The servers run in UTC with `AI_RECALL_RECORD=1`, so the vectors of the agent's queries land in `vectors.npz` next to those of the passages:

```sh
export AI_RECALL_EMBED_URL=http://127.0.0.1:11434/v1/embeddings
AI_RECALL_RECORD=1 python check_server.py --prepare   # index, and write what the server offers
npx ai-crashtest run suite.js --target grounded --record   # and each of the other five
python check_server.py                            # the recorded calls replay without a model
node table.js                                     # the table in the main README
```

Commit `vectors.npz` with `cassettes/`: CI replays the two together.

`AI_RECALL_COMMAND` and `AI_RECALL_PYTHON` point at the `ai-recall` command and at the Python it is installed in, when they are not on the PATH.
