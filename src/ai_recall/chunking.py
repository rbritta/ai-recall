"""Cutting documents into chunks: the unit that is searched, ranked and cited.

A chunk keeps the lines it came from, so a result can be cited as `file.md#L10-L24` and opened there.
Markdown is cut at headings first, and each chunk carries its heading path ("Setup > Install"), which
helps both kinds of search. Everything else is cut at blank lines, then at lines, packed up to
`max_chars`. A single line longer than that is cut by characters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 1200
CHUNKER_VERSION = 2  # a change in how text is cut makes every document be read again
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    text: str
    heading: str = ""
    start_line: int | None = None
    end_line: int | None = None


def chunk_text(text: str, kind: str = "text", max_chars: int = MAX_CHARS) -> list[Chunk]:
    """The chunks of one document. `kind` is markdown, text, code, log or record."""
    if not text or not text.strip():
        return []
    if kind == "markdown":
        return chunk_markdown(text, max_chars)
    if kind == "record":
        if len(text) <= max_chars:
            return [Chunk(text.strip())]
        return [Chunk(c.text) for c in _pack(_blocks(text.splitlines(), 1), max_chars)]
    return _pack(_blocks(text.splitlines(), 1), max_chars)


def chunk_markdown(text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    sections: list[tuple[str, int, list[str]]] = []
    stack: list[tuple[int, str]] = []
    path, start, lines, in_fence, opened = "", 1, [], False, False

    def has_body() -> bool:
        # a heading with nothing under it is not a chunk: its title lives on in the next heading path
        return any(s.strip() for s in (lines[1:] if opened else lines))

    for n, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING.match(line)
        if m:
            if has_body():
                sections.append((path, start, lines))
            level, title = len(m.group(1)), m.group(2).strip()
            stack = [h for h in stack if h[0] < level] + [(level, title)]
            path = " > ".join(t for _, t in stack)
            start, lines, opened = n, [line], True
        else:
            if not lines:
                start = n
            lines.append(line)
    if has_body() or (not sections and any(s.strip() for s in lines)):
        sections.append((path, start, lines))
    out = []
    for heading, first, body in sections:
        for c in _pack(_blocks(body, first), max_chars):
            c.heading = heading
            out.append(c)
    return out


def _blocks(lines: list[str], first: int):
    """Runs of non-blank lines, as (first line number, lines)."""
    run, run_start = [], first
    for i, line in enumerate(lines):
        if not line.strip():
            if run:
                yield run_start, run
                run = []
            continue
        if not run:
            run_start = first + i
        run.append(line)
    if run:
        yield run_start, run


def _pack(blocks, max_chars: int) -> list[Chunk]:
    out: list[Chunk] = []
    parts: list[str] = []
    size, start, end = 0, None, None

    def flush():
        nonlocal parts, size, start, end
        if parts:
            out.append(Chunk("\n\n".join(parts), start_line=start, end_line=end))
        parts, size, start, end = [], 0, None, None

    for first, lines in blocks:
        text = "\n".join(lines)
        if len(text) > max_chars:
            flush()
            out.extend(_split_lines(first, lines, max_chars))
            continue
        if parts and size + len(text) + 2 > max_chars:
            flush()
        if not parts:
            start = first
        parts.append(text)
        size += len(text) + 2
        end = first + len(lines) - 1
    flush()
    return out


def _split_lines(first: int, lines: list[str], max_chars: int) -> list[Chunk]:
    out: list[Chunk] = []
    buf: list[str] = []
    size, start = 0, first
    for i, line in enumerate(lines):
        n = first + i
        if len(line) > max_chars:
            if buf:
                out.append(Chunk("\n".join(buf), start_line=start, end_line=n - 1))
                buf, size = [], 0
            for at in range(0, len(line), max_chars):
                out.append(Chunk(line[at : at + max_chars], start_line=n, end_line=n))
            start = n + 1
            continue
        if buf and size + len(line) + 1 > max_chars:
            out.append(Chunk("\n".join(buf), start_line=start, end_line=n - 1))
            buf, size = [], 0
        if not buf:
            start = n
        buf.append(line)
        size += len(line) + 1
    if buf:
        out.append(Chunk("\n".join(buf), start_line=start, end_line=first + len(lines) - 1))
    return out
