from pathlib import Path

import pytest

from rag_eval.chunking import CHUNKERS, by_structure, fixed_windows
from rag_eval.corpus import Document, clean, load_corpus
from rag_eval.metrics import covers
from rag_eval.questions import load_questions, locate

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = load_corpus(ROOT / "corpus/mcp")
QUESTIONS = load_questions(ROOT / "eval/questions.yaml", DOCUMENTS)


def test_cleaning_removes_markup_but_not_code():
    source = (
        "---\ntitle: Page\n---\nimport X from 'y'\n\n<Note>\nKeep &mdash; this.\n</Note>\n{/* hidden */}\n"
        "<div id=\"a\" />\n```json\n{\"a\": \"<b>\"}\nimport z\n```\nUse <protocol-version> values.\n"
    )
    title, text = clean(source)
    assert title == "Page"
    assert "Keep — this." in text and '{"a": "<b>"}' in text and "import z" in text
    assert "Note" not in text and "hidden" not in text and "import X" not in text and "div" not in text


def test_corpus_is_complete():
    assert len(DOCUMENTS) == 37
    assert all(d.title and d.text.strip() for d in DOCUMENTS)
    assert not any("schema.md" in d.name for d in DOCUMENTS)


@pytest.mark.parametrize("name", CHUNKERS)
def test_chunks_cover_every_document(name):
    for document in DOCUMENTS:
        chunks = CHUNKERS[name](document)
        covered = bytearray(len(document.text))
        for chunk in chunks:
            assert 0 <= chunk.start < chunk.end <= len(document.text) and chunk.document == document.name
            covered[chunk.start:chunk.end] = b"\x01" * (chunk.end - chunk.start)
        missed = "".join(c for c, seen in zip(document.text, covered, strict=True) if not seen)
        assert not missed.strip(), (document.name, missed[:200])


def test_chunk_sizes():
    for document in DOCUMENTS:
        assert all(len(c.text) <= 1200 for c in fixed_windows(document))
        assert all(c.end - c.start <= 1600 for c in by_structure(document))
    with pytest.raises(ValueError):
        fixed_windows(DOCUMENTS[0], size=100, overlap=100)


def test_structure_follows_headings_and_ignores_them_inside_code():
    document = Document("d.md", "Doc", "intro " * 60 + "\n\n## A\n\n" + "a " * 150 + "\n\n```sh\n# not a heading\n```\n"
                        "\n### B\n\n" + "b " * 150 + "\n\n## C\n\n" + "c " * 150 + "\n")
    chunks = by_structure(document)
    assert [c.heading for c in chunks] == ["Doc", "Doc > A", "Doc > A > B", "Doc > C"]
    assert all(c.text.startswith(c.heading) for c in chunks)


def test_there_are_fifty_questions():
    assert len(QUESTIONS) == 50
    assert len({q.question for q, _ in QUESTIONS}) == 50


@pytest.mark.parametrize("name", CHUNKERS)
def test_every_gold_passage_can_be_retrieved_by_each_chunking(name):
    chunks = [c for d in DOCUMENTS for c in CHUNKERS[name](d)]
    for question, spans in QUESTIONS:
        for span in spans:
            assert any(covers(c, span) for c in chunks), (name, question.id)


def test_quotes_must_be_unique_and_present():
    assert locate("two  words", "one two\nwords three") == (4, 13)
    for quote, text in (("absent", "text"), ("a", "a a"), ("  ", "text")):
        with pytest.raises(ValueError):
            locate(quote, text)
