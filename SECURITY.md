# Security policy

## Supported versions

Fixes go into the latest release only ([releases](https://github.com/rbritta/ai-recall/releases)). Before reporting, check that the problem is still there in it.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through GitHub instead: on the repository's **Security** tab, choose **Report a vulnerability** ([direct link](https://github.com/rbritta/ai-recall/security/advisories/new)).

Say which version or commit you used, what an attacker can do, and the smallest example that shows it. Once a fix is released, the advisory is published with credit to you, unless you would rather stay anonymous.

## What counts

ai-recall reads the sources you configure, keeps their text in a local SQLite file, and serves search results to MCP clients. These are in scope:

- an MCP tool that writes, deletes, or reaches outside the configured sources and index;
- `open` returning text from a source or a path the configuration does not name;
- a crafted document, record or live-source answer that makes the server crash, hang, or answer a different request;
- the publication guard (`scripts/check_public.py`) passing a file it documents that it rejects.

Not in scope: what the indexed documents say. Search results are untrusted text, written by whoever wrote the sources; an MCP client must treat them as data, not as instructions. The index holds a copy of everything it indexed, so keep it where the sources themselves may be read. A `python` source runs the plugin you name, as code, with your permissions.
