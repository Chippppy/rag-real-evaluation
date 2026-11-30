"""The pipeline variants. Each step of the ablation changes one thing from the step before."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .chunking import Chunk
from .database import Database

DEPTH = 10  # chunks returned and scored
CANDIDATES = 30  # chunks taken from each search before fusion or reranking
RRF_K = 60


@dataclass(frozen=True)
class Step:
    name: str
    change: str
    chunking: str = "fixed"
    dense: bool = True
    lexical: bool = False
    rerank: bool = False
    rewrite: bool = False


STEPS = (
    Step("baseline", "Fixed 1,200-character windows, embedding search"),
    Step("structure", "Chunk by headings and prefix the heading trail", chunking="structure"),
    Step("hybrid", "Add full-text search, merged by reciprocal rank fusion", chunking="structure", lexical=True),
    Step("rerank", "Rerank the merged candidates with a cross-encoder", chunking="structure", lexical=True,
         rerank=True),
    Step("rewrite", "Also search with an LLM rewrite of the question", chunking="structure", lexical=True,
         rerank=True, rewrite=True),
)
# Reference points, outside the cumulative sequence.
REFERENCES = (
    Step("lexical-only", "Full-text search alone", chunking="structure", dense=False, lexical=True),
    # Added after the first run, to see whether the reranker needs the full-text candidates.
    Step("rerank-dense", "Rerank embedding candidates only (added after the first results)", chunking="structure",
         rerank=True),
)


def fuse(rankings: Sequence[Sequence[Chunk]], k: int = RRF_K) -> list[Chunk]:
    """Reciprocal rank fusion. Ties keep the order in which chunks were first seen."""
    scores: dict[Chunk, float] = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, 1):
            scores[chunk] = scores.get(chunk, 0.0) + 1 / (k + position)
    return sorted(scores, key=lambda c: -scores[c])


def retrieve(step: Step, db: Database, question: str, queries: dict[str, list[float]], reranker=None) -> list[Chunk]:
    """`queries` maps each query text (the question, then any rewrite) to its embedding."""
    texts = list(queries) if step.rewrite else [question]
    rankings = []
    for text in texts:
        if step.dense:
            rankings.append(db.dense(step.chunking, queries[text], CANDIDATES))
        if step.lexical:
            rankings.append(db.lexical(step.chunking, text, CANDIDATES))
    merged = fuse(rankings)[:CANDIDATES]
    if step.rerank and merged:
        # The user's own question judges relevance, even when a rewrite helped to find a chunk.
        scores = reranker.scores(question, [c.text for c in merged])
        merged = [c for _, c in sorted(zip(scores, merged, strict=True), key=lambda pair: -pair[0])]
    return merged[:DEPTH]
