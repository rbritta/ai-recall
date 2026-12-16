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


def test_a_paragraph_on_one_line_is_cut_between_sentences_and_keeps_its_heading():
    sentences = [f"Clause{i} says the warranty covers part {i} of each robot for two years." for i in range(40)]
    text = "# Terms\n\n" + " ".join(sentences) + "\n"
    chunks = chunk_markdown(text, max_chars=500)
    assert chunks[0].text.startswith("# Terms\n\nClause0"), "the heading goes with the text under it"
    for c in chunks:
        assert len(c.text) <= 500
        assert c.text.rstrip().endswith("years."), "cut at the end of a sentence, never inside a word"
    words = " ".join(c.text for c in chunks).split()
    assert sum(w.startswith("Clause") for w in words) == 40


def test_a_line_with_no_sentence_end_is_cut_between_words():
    line = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(line, "text", max_chars=300)
    assert all(len(c.text) <= 300 for c in chunks)
    assert " ".join(c.text for c in chunks).split() == line.split()


def test_lines_are_counted_like_an_editor_counts_them():
    text = "first\x0cstill first\nsecond still second\r\nthird\rfourth\n\nsixth\n"
    chunks = chunk_text(text, "text", max_chars=1000)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 6)], "sixth is line 6, as an editor shows it"


def test_the_title_is_never_a_comment_in_a_code_block():
    from ai_recall.chunking import first_heading

    assert first_heading("```sh\n# install the deps first\n```\n\n# Deploy guide\n", level=1) == "Deploy guide"
    assert first_heading("```sh\n# install the deps first\n```\n", level=1) is None
