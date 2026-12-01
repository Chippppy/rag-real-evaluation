"""The published numbers must follow from the committed results."""

import json
import re
import shutil
from pathlib import Path
from statistics import mean, median

from rag_eval.chunking import Chunk
from rag_eval.corpus import load_corpus
from rag_eval.metrics import measure, paired_interval
from rag_eval.questions import load_questions
from rag_eval.report import write_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/main.json"
DATA = json.loads(RESULTS.read_text())
STEPS = DATA["steps"]
README = " ".join((ROOT / "README.md").read_text().split())


def values(step, metric):
    return [r[metric] for r in STEPS[step]["questions"]]


def score(step, metric):
    return mean(values(step, metric))


def says(text):
    assert " ".join(text.split()) in README, text


def interval(before, after, metric):
    return paired_interval(values(before, metric), values(after, metric))


def milliseconds(step):
    return 1000 * median(values(step, "seconds"))


def test_every_score_can_be_recalculated_from_the_retrieved_spans():
    documents = load_corpus(ROOT / "corpus/mcp")
    questions = {q.id: spans for q, spans in load_questions(ROOT / "eval/questions.yaml", documents)}
    texts = {d.name: d.text for d in documents}
    for name, step in STEPS.items():
        for row in step["questions"]:
            ranked = [Chunk(r["document"], r["start"], r["end"], "", "") for r in row["retrieved"]]
            # The budget metric counts characters. Fixed windows are the document text itself, so
            # it can be rebuilt for them; heading chunks also carry a prefix that is not stored.
            ranked_text = [Chunk(c.document, c.start, c.end, "", texts[c.document][c.start:c.end]) for c in ranked]
            again = measure(ranked_text if step["chunking"] == "fixed" else ranked, questions[row["question"]])
            for metric in ("recall@1", "recall@5", "recall@10", "mrr@10"):
                assert again[metric] == row[metric], (name, row["question"], metric)
            if step["chunking"] == "fixed":
                assert again["recall@budget"] == row["recall@budget"], (name, row["question"])


def test_the_repeat_run_retrieved_the_same_passages():
    repeat = json.loads((ROOT / "results/repeat.json").read_text())

    def outcomes(data):
        return {name: [{k: v for k, v in row.items() if k != "seconds"} for row in step["questions"]]
                for name, step in data["steps"].items()}

    assert outcomes(repeat) == outcomes(DATA)
    assert repeat["questions"] == DATA["questions"] and repeat["models"] == DATA["models"]
    assert repeat["environment"]["started"] != DATA["environment"]["started"]
    assert repeat["environment"]["git_uncommitted_changes"] is False
    says("retrieved the same passages in the same order, for every question and step")


def test_reranking():
    says(f"recall@5 from {score('hybrid', 'recall@5'):.2f} to {score('rerank', 'recall@5'):.2f}")
    says(f"MRR@10 from {score('hybrid', 'mrr@10'):.3f} to {score('rerank', 'mrr@10'):.3f}")
    for metric in ("recall@5", "mrr@10"):
        assert interval("hybrid", "rerank", metric)[1] > 0
    says(f"from {milliseconds('hybrid'):.0f} ms to {milliseconds('rerank'):.0f} ms")


def test_full_text():
    before, after = (score(s, "recall@budget") for s in ("structure", "hybrid"))
    says(f"from {before:.2f} to {after:.2f}")
    assert interval("structure", "hybrid", "recall@budget")[2] < 0
    says(f"only {score('lexical-only', 'recall@10'):.2f} at recall@10")
    says(f"recall@5 was {score('rerank-dense', 'recall@5'):.2f} rather than {score('rerank', 'recall@5'):.2f}")
    assert interval("rerank-dense", "rerank", "recall@5")[1] <= 0


def test_chunking():
    says(f"({score('baseline', 'recall@budget'):.2f} to {score('structure', 'recall@budget'):.2f})")
    assert interval("baseline", "structure", "recall@budget")[1] > 0
    says(f"({score('baseline', 'recall@5'):.2f} to {score('structure', 'recall@5'):.2f})")
    assert abs(interval("baseline", "structure", "recall@5")[1]) < 1e-9


def test_rewriting():
    says(f"MRR@10 {score('rerank', 'mrr@10'):.3f} to {score('rewrite', 'mrr@10'):.3f}")
    assert interval("rerank", "rewrite", "mrr@10")[1] > 0
    assert interval("rerank", "rewrite", "recall@5")[1] <= 1e-9
    says(f"{score('rerank', 'recall@5'):.2f} to {score('rewrite', 'recall@5'):.2f}, is within noise")
    says(f"at {milliseconds('rewrite'):.0f} ms per query instead of {milliseconds('rerank'):.0f} ms")


def test_the_three_failures():
    failed = [r["question"] for r in STEPS["rewrite"]["questions"] if r["recall@10"] < 1]
    assert failed == ["q36", "q39", "q50"]


def test_report_regenerates_exactly(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    shutil.copy(RESULTS, tmp_path / "results/main.json")
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    write_report(tmp_path / "results/main.json", tmp_path)
    for name in ("README.md", "docs/results.md"):
        assert (tmp_path / name).read_text() == (ROOT / name).read_text(), name


def test_run_is_clean_and_uses_the_published_inputs():
    assert DATA["environment"]["git_uncommitted_changes"] is False
    assert len(DATA["questions"]) == 50
    assert not re.search(r"/home/|/Users/", RESULTS.read_text())
    documents = load_corpus(ROOT / "corpus/mcp")
    assert DATA["corpus"]["documents"] == len(documents)
    assert DATA["corpus"]["characters"] == sum(len(d.text) for d in documents)
    says("about 577,000 characters")


def test_every_figure_in_the_write_up_appears_in_the_published_results():
    post = (ROOT / "docs/blog/RagEvaluation-Post.html").read_text()
    body = post.split('<div class="post-body container">')[1].split("</article>")[0]
    text = re.sub(r"<[^>]+>", " ", body)
    published = (ROOT / "README.md").read_text() + (ROOT / "docs/results.md").read_text()
    figures = set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text))
    missing = sorted(f for f in figures if f not in published)
    assert not missing, missing
    for name, label in (("baseline", "Fixed windows"), ("structure", "headings"), ("hybrid", "full-text search"),
                        ("rerank", "reranker"), ("rewrite", "query rewriting")):
        row = f"{score(name, 'recall@5'):.3f}</td><td>{score(name, 'mrr@10'):.3f}</td><td>{milliseconds(name):.0f} ms"
        assert re.search(rf"{re.escape(label)}[^<]*</td><td>{row}", post), name


def test_write_up_images_are_the_current_charts():
    for asset, plot in [
        ("rag-ablation", "ablation"),
        ("rag-ablation-phone", "ablation-phone"),
    ]:
        assert (ROOT / f"docs/assets/{asset}.png").read_bytes() == (ROOT / f"results/plots/{plot}.png").read_bytes()
    post = (ROOT / "docs/blog" / next((ROOT / "docs/blog").glob("*-Post.html")).name).read_text()
    # favicon.png belongs to the website; every picture the post shows must be in this repository.
    for name in re.findall(r'(?:src|srcset)="\.\./assets/([^"]+)"', post):
        assert (ROOT / "docs/assets" / name).is_file(), name
