"""Clients for the local embedding, reranking and chat endpoints of llama-server."""

from __future__ import annotations

import math

import httpx

# The embedding model is trained with these task prefixes.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

REWRITE_PROMPT = (
    "Rewrite the question below as a search query for technical documentation about the Model Context Protocol. "
    "Use the terms the documentation itself would use. Reply with the query only, on one line.\n\nQuestion: "
)


class LocalModel:
    def __init__(self, url: str):
        self.client = httpx.Client(base_url=url, timeout=600.0, trust_env=False)

    def _post(self, path: str, payload: dict) -> dict:
        response = self.client.post(path, json=payload)
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
        return response.json()

    def close(self) -> None:
        self.client.close()


class Embedder(LocalModel):
    def embed(self, texts: list[str], prefix: str, batch: int = 16) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch):
            inputs = [prefix + t for t in texts[start:start + batch]]
            data = sorted(self._post("/v1/embeddings", {"input": inputs})["data"], key=lambda d: d["index"])
            if len(data) != len(inputs):
                raise RuntimeError("the server returned the wrong number of embeddings")
            for item in data:
                norm = math.sqrt(sum(v * v for v in item["embedding"]))
                vectors.append([v / norm for v in item["embedding"]])
        return vectors


class Reranker(LocalModel):
    def scores(self, query: str, passages: list[str]) -> list[float]:
        data = self._post("/v1/rerank", {"query": query, "documents": passages, "top_n": len(passages)})
        results = {r["index"]: r["relevance_score"] for r in data["results"]}
        if set(results) != set(range(len(passages))):
            raise RuntimeError("the server did not score every passage")
        return [results[i] for i in range(len(passages))]


class Rewriter(LocalModel):
    def rewrite(self, question: str) -> str:
        data = self._post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": REWRITE_PROMPT + question}],
            "temperature": 0, "seed": 1, "max_tokens": 1024,
        })
        lines = [line.strip() for line in (data["choices"][0]["message"].get("content") or "").splitlines()]
        lines = [line for line in lines if line]
        if not lines:
            raise RuntimeError("the rewriter returned nothing")
        return lines[-1].strip("\"'`")
