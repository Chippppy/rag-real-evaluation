"""Loads the Markdown corpus as plain text with its heading structure."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
# Components used by the documentation site. Their text is kept; the tags are not.
TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9.]*(?:\s+[^<>]*?)?/?>")
COMMENT = re.compile(r"\{/\*.*?\*/\}|<!--.*?-->", re.DOTALL)
FENCE = re.compile(r"^\s*(```|~~~)")
IMPORT = re.compile(r"^(import|export)\s")


@dataclass(frozen=True)
class Document:
    name: str  # path relative to the corpus root
    title: str
    text: str


def clean(source: str) -> tuple[str, str]:
    """Returns (title, text). Code blocks are left exactly as written."""
    title = ""
    if found := FRONT_MATTER.match(source):
        if line := re.search(r"^title:\s*(.+)$", found[1], re.MULTILINE):
            title = line[1].strip().strip("\"'")
        source = source[found.end():]
    source = COMMENT.sub("", source)
    lines, fenced = [], False
    for line in source.splitlines():
        if FENCE.match(line):
            fenced = not fenced
            lines.append(line.rstrip())
        elif fenced:
            lines.append(line.rstrip())
        elif not IMPORT.match(line):
            lines.append(html.unescape(TAG.sub("", line)).rstrip())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    return title, text


def load_corpus(root: Path) -> list[Document]:
    documents = []
    for path in sorted(root.rglob("*.md")):
        title, text = clean(path.read_text(encoding="utf-8"))
        documents.append(Document(path.relative_to(root).as_posix(), title or path.stem, text))
    if not documents:
        raise ValueError(f"no documents under {root}")
    return documents
