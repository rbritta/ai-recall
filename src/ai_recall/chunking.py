"""Cutting documents into chunks: the unit that is searched, ranked and cited.

A chunk keeps the lines it came from, so a result can be cited as `file.md#L10-L24` and opened there.
Markdown is cut at headings first, and each chunk carries its heading path ("Setup > Install"), which
helps both kinds of search. Everything else is cut at blank lines, then at lines, packed up to
`max_chars`. A single line longer than that (a paragraph written on one line) is cut at the end of a
sentence, or else between words; its parts share the line, so they are cited as `#c3`, `#c4`.

Lines are counted the way editors and git count them: at "\\n", "\\r\\n" and "\\r", and nowhere else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 1200
CHUNKER_VERSION = 3  # a change in how text is cut makes every document be read again
HEADING = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")  # a closing run of # needs a space before it: "C#" keeps its #
FENCE = re.compile(r"^\s*(```|~~~)")
SENTENCE_END = re.compile(r"[.!?;:][\"')\]]*\s")


@dataclass
class Chunk:
    text: str
    heading: str = ""
    start_line: int | None = None
    end_line: int | None = None


def split_lines(text: str) -> list[str]:
    """Lines as editors number them (str.splitlines also breaks at form feeds and U+2028)."""
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def chunk_text(text: str, kind: str = "text", max_chars: int = MAX_CHARS) -> list[Chunk]:
    """The chunks of one document. `kind` is markdown, text, code, log or record."""
    if not text or not text.strip():
        return []
    if kind == "markdown":
        return chunk_markdown(text, max_chars)
    if kind == "record":
        if len(text) <= max_chars:
            return [Chunk(text.strip())]
        return [Chunk(c.text) for c in _pack(_blocks(split_lines(text), 1), max_chars)]
    return _pack(_blocks(split_lines(text), 1), max_chars)


def first_heading(text: str, level: int | None = None) -> str | None:
    """The first markdown heading (of `level`, if given) outside code fences."""
    in_fence = False
    for line in split_lines(text):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        m = None if in_fence else HEADING.match(line)
        if m and (level is None or len(m.group(1)) == level):
            return m.group(2).strip()
    return None


def chunk_markdown(text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    sections: list[tuple[str, int, list[str]]] = []
    stack: list[tuple[int, str]] = []
    path, start, lines, in_fence, opened = "", 1, [], False, False

    def has_body() -> bool:
        # a heading with nothing under it is not a chunk: its title lives on in the next heading path
        return any(s.strip() for s in (lines[1:] if opened else lines))

    for n, line in enumerate(split_lines(text), 1):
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


def _units(blocks, max_chars: int):
    """What packing works with: (text, line, joiner). A block that fits is one unit; a bigger one is its
    lines, and a line bigger than a chunk is its pieces. The joiner goes in front of a unit that does not
    start a chunk: a blank line between blocks, a newline between lines, a space between pieces."""
    for first, lines in blocks:
        text = "\n".join(lines)
        if len(text) <= max_chars:
            yield text, first, first + len(lines) - 1, "\n\n"
            continue
        for i, line in enumerate(lines):
            joiner = "\n\n" if i == 0 else "\n"
            for j, piece in enumerate(_pieces(line, max_chars)):
                yield piece, first + i, first + i, joiner if j == 0 else " "


def _pieces(line: str, max_chars: int) -> list[str]:
    """A line cut to fit: at the last sentence end in the second half of the room, else at the last space,
    else (a line with no spaces) by characters."""
    out, rest = [], line
    while len(rest) > max_chars:
        room = rest[: max_chars + 1]
        ends = [m.end() for m in SENTENCE_END.finditer(room) if m.end() > max_chars // 2]
        cut = ends[-1] if ends else room.rfind(" ")
        if cut <= max_chars // 4:
            cut = max_chars
        out.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        out.append(rest)
    return out


def _pack(blocks, max_chars: int) -> list[Chunk]:
    out: list[Chunk] = []
    text, start, end = "", None, None
    for unit, first, last, joiner in _units(blocks, max_chars):
        if text and len(text) + len(joiner) + len(unit) > max_chars:
            out.append(Chunk(text, start_line=start, end_line=end))
            text = ""
        if not text:
            text, start = unit, first
        else:
            text += joiner + unit
        end = last
    if text:
        out.append(Chunk(text, start_line=start, end_line=end))
    return out
