"""Recursive text chunking with overlap, keeping page numbers and section headings."""

import re
from dataclasses import dataclass, field
from typing import List

from .loaders import Page

_SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str  # file name / document title
    page: int
    text: str
    section: str = ""
    url: str = ""
    metadata: dict = field(default_factory=dict)


def _split(text: str, size: int, separators: List[str]) -> List[str]:
    """Split on the coarsest separator that gives pieces <= size, recursing as needed."""
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = separators[0], separators[1:]
    parts, out = text.split(sep), []
    for part in parts:
        piece = part + (sep if sep.strip() == "." else "")
        out.extend(_split(piece, size, rest) if len(piece) > size else [piece])
    return out


def _merge(pieces: List[str], size: int, overlap: int) -> List[str]:
    chunks, current = [], ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if current and len(current) + 1 + len(piece) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail[tail.find(" ") + 1 :] if " " in tail else tail) + " " + piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: List[Page], doc_id: str, source: str, size: int, overlap: int, url: str = "") -> List[Chunk]:
    chunks: List[Chunk] = []
    section = ""
    for page in pages:
        # Split by markdown headings first so each chunk knows its section.
        blocks = re.split(r"(?m)^(#{1,6} .+)$", page.text)
        for block in blocks:
            if re.match(r"^#{1,6} ", block):
                section = block.lstrip("#").strip()
                continue
            for text in _merge(_split(block, size, _SEPARATORS), size, overlap):
                chunks.append(
                    Chunk(
                        id=f"{doc_id}-{len(chunks)}",
                        doc_id=doc_id,
                        source=source,
                        page=page.page,
                        text=text,
                        section=section,
                        url=url,
                    )
                )
    return chunks
