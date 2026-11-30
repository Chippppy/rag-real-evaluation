"""Indexing, evaluation and report over the real corpus and database, with stand-in models."""

import json
from pathlib import Path

import pytest
from fakes import OverlapReranker, WordEmbedder

from rag_eval.corpus import load_corpus
from rag_eval.database import Database
from rag_eval.evaluate import evaluate, index
from rag_eval.questions import load_questions
from rag_eval.report import write_report

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end(database_url, tmp_path):
    documents = load_corpus(ROOT / "corpus/mcp")
    questions = load_questions(ROOT / "eval/questions.yaml", documents)
    db = Database(database_url)
    chunking = index(db, documents, WordEmbedder())
    rewrites = {q.id: {"text": q.question + " protocol", "seconds": 0.01} for q, _ in questions}
    steps = evaluate(db, questions, WordEmbedder(), OverlapReranker(), rewrites)
    db.close()

    assert chunking["fixed"]["chunks"] > 100 and chunking["structure"]["chunks"] > 100
    assert list(steps) == ["baseline", "structure", "hybrid", "rerank", "rewrite", "lexical-only", "rerank-dense"]
    for step in steps.values():
        assert len(step["questions"]) == 50
        for row in step["questions"]:
            assert 0 <= row["recall@1"] <= row["recall@5"] <= row["recall@10"] <= 1
            assert 1 <= len(row["retrieved"]) <= 10
    # Ten random chunks of several hundred would answer about one question in fifty. Even crude
    # word-matching stand-ins do far better, which shows that scoring and indexing line up.
    assert sum(r["recall@10"] for r in steps["hybrid"]["questions"]) > 20

    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "README.md").write_text("a\n<!-- results:start -->\nold\n<!-- results:end -->\nb\n")
    data = {"environment": {"gpu": "Fake GPU"}, "steps": steps,
            "corpus": {"documents": len(documents), "characters": 1, "chunking": chunking},
            "questions": [q.model_dump() for q, _ in questions]}
    results = tmp_path / "results/r.json"
    results.write_text(json.dumps(data))
    write_report(results, tmp_path)
    first = (tmp_path / "docs/results.md").read_text()
    assert "Paired" not in first and "paired bootstrap" in first and "| baseline |" in first
    assert "\nold\n" not in (tmp_path / "README.md").read_text()
    write_report(results, tmp_path)
    assert (tmp_path / "docs/results.md").read_text() == first

    data["steps"]["hybrid"]["questions"].pop()
    results.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="does not cover"):
        write_report(results, tmp_path)
