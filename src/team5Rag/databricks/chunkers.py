"""
chunkers.py — chunking strategies (class-based, pluggable).

SectionAwareChunker splits regulatory text on ``Article N`` boundaries, then
applies an inner Chunker strategy per section. The strategy is chosen by the
``config.SEMANTIC_CHUNKING`` toggle (env ``TEAM5_SEMANTIC_CHUNKING``): recursive
character splitting (default) or embedding-driven semantic chunking.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from team5Rag.databricks import config

# EU-style article headers at line start: "Article 5", "Article 17a".
_ARTICLE_HEADER = re.compile(r"(?m)^\s*(Article\s+\d+[a-z]?)\b")


class Chunker(ABC):
    """Splits a block of text into a list of chunk strings."""

    @abstractmethod
    def split(self, text: str) -> list[str]:
        ...


class RecursiveChunker(Chunker):
    """Fixed-size recursive character splitting (LangChain), 1000/200 by default."""

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None) -> None:
        # `is None` (not `or`) so an explicit 0 is honoured.
        self.chunk_size = config.CHUNK_SIZE if chunk_size is None else chunk_size
        self.chunk_overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap

    def split(self, text: str) -> list[str]:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        return [c.strip() for c in splitter.split_text(text) if c.strip()]


class SemanticChunker(Chunker):
    """Embedding-driven semantic chunking (LangChain experimental + Azure embeddings).

    Calls the embedding API while chunking (including on Spark executors), so it
    fails fast without credentials and size-caps oversized chunks.
    """

    def __init__(self, breakpoint_percentile: int | None = None, max_chars: int | None = None) -> None:
        self.breakpoint_percentile = (
            config.SEMANTIC_BREAKPOINT_PERCENTILE if breakpoint_percentile is None else breakpoint_percentile
        )
        self.max_chars = config.SEMANTIC_MAX_CHARS if max_chars is None else max_chars
        self._splitter = None  # built lazily
        fallback_overlap = config.CHUNK_OVERLAP if config.CHUNK_OVERLAP < self.max_chars else 0
        self._fallback = RecursiveChunker(chunk_size=self.max_chars, chunk_overlap=fallback_overlap)

    def _get_splitter(self):
        if self._splitter is None:
            if not config.AZURE_OPENAI_API_KEY:
                raise RuntimeError(
                    "AZURE_OPENAI_API_KEY is not set — semantic chunking calls the Azure "
                    "embedding API. Set it (in .env locally, or the cluster secret scope for "
                    "distributed runs), or set TEAM5_SEMANTIC_CHUNKING=false (recursive)."
                )
            from langchain_experimental.text_splitter import SemanticChunker as _LCSemanticChunker
            from langchain_openai import AzureOpenAIEmbeddings

            embeddings = AzureOpenAIEmbeddings(
                azure_deployment=config.EMBEDDING_DEPLOYMENT,
                openai_api_version=config.AZURE_OPENAI_API_VERSION,
                azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
                openai_api_key=config.AZURE_OPENAI_API_KEY,
            )
            self._splitter = _LCSemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=self.breakpoint_percentile,
            )
        return self._splitter

    def split(self, text: str) -> list[str]:
        if not text.strip():
            return []
        chunks = [c.strip() for c in self._get_splitter().split_text(text) if c.strip()]
        # Re-split anything over max_chars so a long article can't exceed the Gold token limit.
        capped: list[str] = []
        for chunk in chunks:
            if len(chunk) <= self.max_chars:
                capped.append(chunk)
            else:
                capped.extend(self._fallback.split(chunk))
        return capped


def get_chunker() -> Chunker:
    """Return the inner strategy per ``config.SEMANTIC_CHUNKING``: semantic if True, else recursive."""
    return SemanticChunker() if config.SEMANTIC_CHUNKING else RecursiveChunker()


class SectionAwareChunker:
    """Split on ``Article N`` boundaries, then apply an inner Chunker per section.

    Returns ``[{section_reference, content}, ...]``; preamble before the first
    article is tagged ``section_reference=None``.
    """

    def __init__(self, inner: Chunker | None = None) -> None:
        self.inner = inner or get_chunker()

    @staticmethod
    def split_into_sections(text: str) -> list[tuple[str | None, str]]:
        matches = list(_ARTICLE_HEADER.finditer(text))
        if not matches:
            return [(None, text)]

        sections: list[tuple[str | None, str]] = []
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
