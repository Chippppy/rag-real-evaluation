"""Retrieval metrics, judged against passage spans so that any chunking can be compared."""

from __future__ import annotations

import random
from collections.abc import Sequence
from statistics import mean

from .chunking import Chunk
from .questions import Span


def covers(chunk: Chunk, span: Span) -> bool:
    """Whether the chunk holds at least half of the gold passage."""
    if chunk.document != span.document:
        return False
    overlap = min(chunk.end, span.end) - max(chunk.start, span.start)
    return overlap * 2 >= span.end - span.start


def recall(ranked: Sequence[Chunk], spans: Sequence[Span]) -> float:
    """Share of the gold passages found anywhere in the ranked chunks."""
    return sum(any(covers(c, s) for c in ranked) for s in spans) / len(spans)


def reciprocal_rank(ranked: Sequence[Chunk], spans: Sequence[Span], depth: int = 10) -> float:
    for position, chunk in enumerate(ranked[:depth], 1):
        if any(covers(chunk, s) for s in spans):
            return 1 / position
    return 0.0


def within_budget(ranked: Sequence[Chunk], characters: int) -> list[Chunk]:
    """The leading chunks that fit a context budget: fair to short and long chunks alike."""
    chosen, used = [], 0
    for chunk in ranked:
        used += len(chunk.text)
        if used > characters:
            break
        chosen.append(chunk)
    return chosen


BUDGET = 6000


def measure(ranked: Sequence[Chunk], spans: Sequence[Span]) -> dict[str, float]:
    return {
        "recall@1": recall(ranked[:1], spans),
        "recall@5": recall(ranked[:5], spans),
        "recall@10": recall(ranked[:10], spans),
        "mrr@10": reciprocal_rank(ranked, spans),
        "recall@budget": recall(within_budget(ranked, BUDGET), spans),
    }


def paired_interval(before: Sequence[float], after: Sequence[float], seed: int = 1,
                    resamples: int = 10000) -> tuple[float, float, float]:
    """Mean per-question change and its 95% bootstrap interval."""
    differences = [b - a for a, b in zip(before, after, strict=True)]
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(resamples))
    return mean(differences), means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
