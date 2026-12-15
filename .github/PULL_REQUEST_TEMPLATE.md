## What changed

<!-- One or two sentences. Link the issue it closes, if any. -->

## Why

<!-- The problem it solves, or what it makes possible. -->

## How it was tested

<!-- The tests added or changed, and what you checked by hand (OS, embedder, MCP client). -->

## Checklist

- [ ] Tests cover the change; a bug fix comes with a test that fails without it
- [ ] `pytest`, `ruff check .` and `ruff format --check .` pass
- [ ] `CHANGELOG.md` has a line under `Unreleased`
- [ ] README and AGENTS.md describe the change, when the API, an option or the behavior changed
- [ ] The demo eval still passes its gates, and the README shows its current numbers
- [ ] No new runtime dependency beyond numpy, and only made-up data in examples and tests
- [ ] `python scripts/check_public.py` passes (English only, no personal data)
