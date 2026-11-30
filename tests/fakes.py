"""Deterministic stand-ins for the models: a bag-of-words embedder and an overlap reranker."""

import hashlib
import math
import re

from rag_eval.database import DIMENSIONS


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class WordEmbedder:
    def embed(self, texts, prefix, batch=16):
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for word in words(text):
                vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


class OverlapReranker:
    def scores(self, query, passages):
        wanted = set(words(query))
        return [len(wanted & set(words(p))) / (1 + len(words(p)) ** 0.5) for p in passages]
