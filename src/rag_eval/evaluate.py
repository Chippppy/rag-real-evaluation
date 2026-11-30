"""Indexes the corpus, runs every pipeline step and records per-question results."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from .chunking import CHUNKERS
from .corpus import Document
from .database import Database
from .metrics import measure
from .models import DOCUMENT_PREFIX, QUERY_PREFIX
from .questions import Question, Span
from .retrieval import REFERENCES, STEPS, retrieve


def index(db: Database, documents: list[Document], embedder) -> dict:
    db.reset()
    stats = {}
    for name, chunker in CHUNKERS.items():
        chunks = [c for d in documents for c in chunker(d)]
        start = time.perf_counter()
        vectors = embedder.embed([c.text for c in chunks], DOCUMENT_PREFIX)
        seconds = time.perf_counter() - start
        db.insert(name, chunks, vectors)
        stats[name] = {"chunks": len(chunks), "mean_characters": round(mean(len(c.text) for c in chunks)),
                       "embedding_seconds": round(seconds, 2)}
    return stats


def evaluate(db: Database, questions: list[tuple[Question, list[Span]]], embedder, reranker,
             rewrites: dict[str, dict]) -> dict:
    """`rewrites` maps a question id to {"text": rewritten query, "seconds": time taken}."""
    steps = {}
    for step in (*STEPS, *REFERENCES):
        rows = []
        for question, spans in questions:
            texts = [question.question]
            if step.rewrite:
                texts.append(rewrites[question.id]["text"])
            start = time.perf_counter()
            vectors = embedder.embed(texts, QUERY_PREFIX) if step.dense else [[]] * len(texts)
            ranked = retrieve(step, db, question.question, dict(zip(texts, vectors, strict=True)), reranker)
            seconds = time.perf_counter() - start
            if step.rewrite:
                seconds += rewrites[question.id]["seconds"]
            rows.append({
                "question": question.id, "seconds": round(seconds, 4), **measure(ranked, spans),
                "retrieved": [{"document": c.document, "start": c.start, "end": c.end} for c in ranked],
            })
        steps[step.name] = {"change": step.change, "chunking": step.chunking, "questions": rows}
    return steps


def environment(root: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=root).stdout.strip()

    return {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"), "git_uncommitted_changes": bool(git("status", "--porcelain")),
        "platform": platform.platform(), "python": platform.python_version(),
    }


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
