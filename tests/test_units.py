import json

import httpx
import pytest

from rag_eval.chunking import Chunk
from rag_eval.metrics import measure, paired_interval, recall, reciprocal_rank, within_budget
from rag_eval.models import DOCUMENT_PREFIX, Embedder, Reranker, Rewriter
from rag_eval.questions import Span
from rag_eval.retrieval import STEPS, fuse


def chunk(start, end, document="d", text=None):
    return Chunk(document, start, end, "", text or "x" * (end - start))


def test_relevance_needs_half_the_passage_in_the_same_document():
    span = [Span("d", 100, 200)]
    assert recall([chunk(0, 150)], span) == 1
    assert recall([chunk(0, 149)], span) == 0
    assert recall([chunk(100, 200, "other")], span) == 0


def test_metrics():
    ranked = [chunk(0, 10), chunk(100, 200), chunk(500, 600)]
    spans = [Span("d", 110, 120), Span("d", 900, 950)]
    assert recall(ranked[:1], spans) == 0 and recall(ranked, spans) == 0.5
    assert reciprocal_rank(ranked, spans) == 0.5
    assert reciprocal_rank(ranked, spans, depth=1) == 0
    assert measure(ranked, spans)["recall@5"] == 0.5


def test_budget_counts_characters_in_rank_order():
    ranked = [chunk(0, 10, text="a" * 4000), chunk(10, 20, text="b" * 2000), chunk(20, 30, text="c")]
    assert within_budget(ranked, 6000) == ranked[:2]
    assert within_budget(ranked, 3999) == []


def test_paired_interval():
    difference, low, high = paired_interval([0, 0, 0, 0], [1, 1, 1, 1])
    assert (difference, low, high) == (1, 1, 1)
    difference, low, high = paired_interval([0, 1] * 25, [1, 0] * 25)
    assert difference == 0 and low < 0 < high
    with pytest.raises(ValueError):
        paired_interval([0], [0, 1])


def test_rank_fusion_rewards_agreement():
    a, b, c = chunk(0, 1), chunk(1, 2), chunk(2, 3)
    assert fuse([[a, b], [c, b]])[0] == b
    assert fuse([[a], []]) == [a]
    assert fuse([]) == []


def test_each_step_changes_one_thing():
    for before, after in zip(STEPS, STEPS[1:], strict=False):
        fields = ("chunking", "dense", "lexical", "rerank", "rewrite")
        assert sum(getattr(before, f) != getattr(after, f) for f in fields) == 1, after.name


def client(cls, handler):
    model = cls("http://127.0.0.1:1")
    model.client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    return model


def test_embeddings_are_prefixed_ordered_normalised_and_batched():
    sent = []

    def handler(request):
        inputs = json.loads(request.content)["input"]
        sent.append(inputs)
        data = [{"index": i, "embedding": [3.0 * (i + 1), 4.0 * (i + 1)]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": data[::-1]})

    vectors = client(Embedder, handler).embed(["a", "b", "c"], DOCUMENT_PREFIX, batch=2)
    assert sent == [["search_document: a", "search_document: b"], ["search_document: c"]]
    assert vectors == [[0.6, 0.8]] * 3


@pytest.mark.parametrize("cls, call, reply", [
    (Embedder, lambda m: m.embed(["a", "b"], ""), httpx.Response(200, json={"data": []})),
    (Reranker, lambda m: m.scores("q", ["a", "b"]),
     httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1}]})),
    (Rewriter, lambda m: m.rewrite("q"), httpx.Response(200, json={"choices": [{"message": {"content": " \n"}}]})),
    (Embedder, lambda m: m.embed(["a"], ""), httpx.Response(500, text="boom")),
])
def test_incomplete_model_replies_are_errors(cls, call, reply):
    with pytest.raises(RuntimeError):
        call(client(cls, lambda r: reply))


def test_reranker_and_rewriter():
    scores = {"results": [{"index": 1, "relevance_score": 2.0}, {"index": 0, "relevance_score": -1.0}]}
    assert client(Reranker, lambda r: httpx.Response(200, json=scores)).scores("q", ["a", "b"]) == [-1.0, 2.0]
    answer = {"choices": [{"message": {"content": "Thinking.\n\"tools/list pagination\"\n"}}]}
    assert client(Rewriter, lambda r: httpx.Response(200, json=answer)).rewrite("q") == "tools/list pagination"
