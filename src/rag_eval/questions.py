"""The evaluation set: questions, and the passages that answer them."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from .corpus import Document


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Gold(Strict):
    document: str
    quote: str  # copied from the document; whitespace may differ


class Question(Strict):
    id: str
    question: str
    gold: list[Gold]


@dataclass(frozen=True)
class Span:
    document: str
    start: int
    end: int


def locate(quote: str, text: str) -> tuple[int, int]:
    """The only place the quote occurs, ignoring how whitespace is wrapped."""
    words = quote.split()
    if not words:
        raise ValueError("empty quote")
    found = list(re.finditer(r"\s+".join(map(re.escape, words)), text))
    if len(found) != 1:
        raise ValueError(f"quote occurs {len(found)} times: {quote[:60]!r}")
    return found[0].span()


def load_questions(path: Path, documents: list[Document]) -> list[tuple[Question, list[Span]]]:
    texts = {d.name: d.text for d in documents}
    out = []
    for entry in yaml.safe_load(path.read_text()):
        question = Question(**entry)
        if not question.gold:
            raise ValueError(f"{question.id} has no gold passage")
        spans = []
        for gold in question.gold:
            if gold.document not in texts:
                raise ValueError(f"{question.id}: no document {gold.document!r}")
            try:
                spans.append(Span(gold.document, *locate(gold.quote, texts[gold.document])))
            except ValueError as error:
                raise ValueError(f"{question.id}: {error}") from None
        out.append((question, spans))
    ids = [q.id for q, _ in out]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question ids")
    return out
