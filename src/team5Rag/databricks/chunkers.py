"""
chunkers.py  —  CHUNKING STRATEGIES  (class-based, pluggable)
============================================================

Splits a block of text into retrieval-sized chunks. The algorithm is a
swappable *strategy* class (a :class:`Chunker`), so the Silver layer asks for
*a* chunker without knowing which one it gets — add a new strategy later by
writing a class, never by editing the call site.

Today the strategy is recursive character splitting (:class:`RecursiveChunker`).
:class:`SectionAwareChunker` wraps the inner strategy: it first splits
regulatory text on ``Article N`` boundaries (so a chunk rarely straddles two
articles), then applies the inner chunker *within* each section.

Why a strategy class rather than a flag in one function: a future strategy (e.g.
semantic chunking) has different dependencies and cost; keeping strategies as
interchangeable objects means the chunking call site never has to care which one
it received.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from team5Rag.databricks import config

# Matches EU-style article headers at the start of a line: "Article 5", "Article 17a".
_ARTICLE_HEADER = re.compile(r"(?m)^\s*(Article\s+\d+[a-z]?)\b")


# =============================================================================
# Inner chunking strategies (operate on a single block of text)
# =============================================================================
class Chunker(ABC):
    """Splits a block of text into a list of chunk strings."""

    @abstractmethod
    def split(self, text: str) -> list[str]:
        ...


class RecursiveChunker(Chunker):
    """Fixed-size recursive character splitting (LangChain).

    Size/overlap default to the configured values (``config.CHUNK_SIZE`` /
    ``CHUNK_OVERLAP``); 1000/200 keeps chunks self-contained with enough overlap
    to preserve article references that straddle a boundary.
    """

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None) -> None:
        # `is None` (not `or`) so an explicit 0 (e.g. no overlap) is honoured.
        self.chunk_size = config.CHUNK_SIZE if chunk_size is None else chunk_size
        self.chunk_overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap

    def split(self, text: str) -> list[str]:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        return [c.strip() for c in splitter.split_text(text) if c.strip()]


def get_chunker() -> Chunker:
    """Return the configured inner chunking strategy (currently recursive).

    A single seam for swapping the strategy later (e.g. a semantic chunker)
    without touching :class:`SectionAwareChunker` or ``silver.py``.
    """
    return RecursiveChunker()


# =============================================================================
# Section-aware wrapper (article boundaries + inner strategy)
# =============================================================================
class SectionAwareChunker:
    """Split on ``Article N`` boundaries, then apply an inner chunker per section.

    Returns ``[{section_reference, content}, ...]``. Text before the first
    article (recitals/preamble) is tagged ``section_reference=None``; documents
    with no article headers are chunked as a single section.
    """

    def __init__(self, inner: Chunker | None = None) -> None:
        self.inner = inner or get_chunker()

    @staticmethod
    def split_into_sections(text: str) -> list[tuple[str | None, str]]:
        matches = list(_ARTICLE_HEADER.finditer(text))
        if not matches:
            return [(None, text)]

        sections: list[tuple[str | None, str]] = []
        # Preamble before the first article header.
        if matches[0].start() > 0:
            preamble = text[: matches[0].start()].strip()
            if preamble:
                sections.append((None, preamble))

        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            section_ref = match.group(1).strip()
            section_text = text[start:end].strip()
            if section_text:
                sections.append((section_ref, section_text))
        return sections

    def chunk(self, text: str) -> list[dict]:
        chunks: list[dict] = []
        for section_ref, section_text in self.split_into_sections(text):
            for piece in self.inner.split(section_text):
                chunks.append({"section_reference": section_ref, "content": piece})
        return chunks
