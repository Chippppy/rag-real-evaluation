"""Two ways of cutting documents into passages. Offsets point into the cleaned text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import FENCE, Document

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


@dataclass(frozen=True)
class Chunk:
    document: str
    start: int
    end: int
    heading: str  # breadcrumb, empty for fixed windows
    text: str  # what is embedded and indexed


def fixed_windows(document: Document, size: int = 1200, overlap: int = 200) -> list[Chunk]:
    """The baseline: equal character windows that ignore the document's structure."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than the window")
    chunks, start, text = [], 0, document.text
    while True:
        end = min(start + size, len(text))
        chunks.append(Chunk(document.name, start, end, "", text[start:end]))
        if end == len(text):
            return chunks
        start = end - overlap


def _sections(text: str) -> list[tuple[int, int, list[str]]]:
    """(start, end, headings) for each run of text under one heading."""
    sections, trail, fenced = [], [], False
    start, offset = 0, 0
    for line in text.splitlines(keepends=True):
        if FENCE.match(line):
            fenced = not fenced
        found = None if fenced else HEADING.match(line.rstrip("\n"))
        if found:
            if offset > start:
                sections.append((start, offset, [h for _, h in trail]))
            level = len(found[1])
            trail = [(depth, h) for depth, h in trail if depth < level] + [(level, found[2])]
            start = offset
        offset += len(line)
    sections.append((start, len(text), [h for _, h in trail]))
    return sections


def _pieces(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Cut a long section at blank lines, falling back to a hard cut for a huge paragraph."""
    pieces = []
    while end - start > limit:
        cut = text.rfind("\n\n", start + limit // 3, start + limit)
        if cut == -1:
            cut = text.rfind("\n", start + limit // 3, start + limit)
        cut = start + limit if cut == -1 else cut + 1
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces


def by_structure(document: Document, limit: int = 1600, merge_below: int = 200) -> list[Chunk]:
    """One passage per section, long sections split at paragraphs, each prefixed with its headings."""
    spans: list[tuple[int, int, list[str]]] = []
    for start, end, headings in _sections(document.text):
        # A heading with almost no text of its own travels with what follows it.
        if spans and spans[-1][1] - spans[-1][0] < merge_below and end - spans[-1][0] <= limit:
            start = spans.pop()[0]
        spans.append((start, end, headings))
    chunks = []
    for start, end, headings in spans:
        trail = " > ".join([document.title, *headings])
        for begin, stop in _pieces(document.text, start, end, limit):
            body = document.text[begin:stop]
            if body.strip():
                chunks.append(Chunk(document.name, begin, stop, trail, f"{trail}\n\n{body.strip()}"))
    return chunks


CHUNKERS = {"fixed": fixed_windows, "structure": by_structure}
