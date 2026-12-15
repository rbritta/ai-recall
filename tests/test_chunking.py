from ai_recall.chunking import chunk_markdown, chunk_text


def test_markdown_is_cut_at_headings_with_their_path_and_lines():
    text = "# Guide\n\nIntro line.\n\n## Install\n\nRun it.\nThen check.\n\n### Windows\n\nUse the installer.\n"
    chunks = chunk_markdown(text)
    assert [c.heading for c in chunks] == ["Guide", "Guide > Install", "Guide > Install > Windows"]
    assert (chunks[1].start_line, chunks[1].end_line) == (5, 8)
    assert "Run it." in chunks[1].text and "## Install" in chunks[1].text
    assert (chunks[2].start_line, chunks[2].end_line) == (10, 12)


def test_a_heading_inside_a_code_fence_is_not_a_heading():
    text = "# Doc\n\n```bash\n# not a heading\necho hi\n```\n"
    chunks = chunk_markdown(text)
    assert len(chunks) == 1 and chunks[0].heading == "Doc"


def test_sibling_headings_replace_each_other_in_the_path():
    text = "# A\n\n## B\n\nb\n\n## C\n\nc\n\n# D\n\nd\n"
    assert [c.heading for c in chunk_markdown(text)] == ["A > B", "A > C", "D"]


def test_paragraphs_are_packed_up_to_the_limit():
    paras = [f"paragraph {i} " + "x" * 80 for i in range(10)]
    chunks = chunk_text("\n\n".join(paras), "text", max_chars=300)
    assert all(len(c.text) <= 300 for c in chunks)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert "".join(c.text for c in chunks).count("paragraph") == 10


def test_a_long_block_is_cut_by_lines_and_keeps_its_line_numbers():
    lines = [f"2026-12-01 10:00:{i:02d} event number {i}" for i in range(60)]
    chunks = chunk_text("\n".join(lines), "log", max_chars=200)
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 60
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_line == a.end_line + 1


def test_a_single_huge_line_is_cut_by_characters():
    chunks = chunk_text("a" * 2500, "text", max_chars=1000)
    assert [len(c.text) for c in chunks] == [1000, 1000, 500]
    assert all(c.start_line == 1 for c in chunks)


def test_records_have_no_lines_and_empty_text_has_no_chunks():
    assert chunk_text("hello there", "record")[0].start_line is None
    assert chunk_text("   \n  ", "markdown") == []
