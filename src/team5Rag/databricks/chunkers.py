"""
chunkers.py  —  CHUNKING STRATEGIES  (class-based, pluggable)
============================================================

Splits a block of text into retrieval-sized chunks. The algorithm is a
swappable *strategy* class (a :class:`Chunker`), so the Silver layer asks for
*a* chunker without knowing which one it gets — add a new strategy later by
writing a class, never by editing the call site.

The strategy is a simple True/False toggle (``config.SEMANTIC_CHUNKING`` / env
``TEAM5_SEMANTIC_CHUNKING``): recursive character splitting
(:class:`RecursiveChunker`, the default) or embedding-driven semantic chunking
(:class:`SemanticChunker`). :class:`SectionAwareChunker` wraps the chosen inner
strategy: it first splits regulatory text on ``Article N`` boundaries (so a
chunk rarely straddles two articles), then applies the inner chunker *within*
each section.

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


class SemanticChunker(Chunker):
    """Embedding-driven semantic chunking (LangChain experimental).

    Cuts where the meaning shifts most, producing fewer, more topically-coherent
    chunks. Uses the project's Azure OpenAI embeddings — the SAME model family the
    Gold layer uses — so chunk boundaries reflect the space the documents are
    stored in. NB: this calls the embedding API *while chunking* (extra
    cost/latency), including on Spark executors under ``mapInPandas`` (which then
    need the Azure credentials).
    """

    def __init__(self, breakpoint_percentile: int | None = None, max_chars: int | None = None) -> None:
        # `is None` (not `or`) so an explicit 0 is honoured.
        self.breakpoint_percentile = (
            config.SEMANTIC_BREAKPOINT_PERCENTILE if breakpoint_percentile is None else breakpoint_percentile
        )
        self.max_chars = config.SEMANTIC_MAX_CHARS if max_chars is None else max_chars
        self._splitter = None  # built lazily (the embeddings client is heavy)
        # Used to re-split any oversized semantic chunk. Keep the overlap strictly
        # below the size or RecursiveCharacterTextSplitter raises.
        fallback_overlap = config.CHUNK_OVERLAP if config.CHUNK_OVERLAP < self.max_chars else 0
        self._fallback = RecursiveChunker(chunk_size=self.max_chars, chunk_overlap=fallback_overlap)

    def _get_splitter(self):
        if self._splitter is None:
            # Fail fast with an actionable message if Azure creds are missing —
            # semantic chunking calls the embedding API, including on executors
            # under distributed=True. Mirrors gold.py's credential guard.
            if not config.AZURE_OPENAI_API_KEY:
                raise RuntimeError(
                    "AZURE_OPENAI_API_KEY is not set — semantic chunking calls the Azure "
                    "embedding API. Set the credential (in .env locally, or the cluster secret "
                    "scope for distributed runs), or set TEAM5_SEMANTIC_CHUNKING=false (recursive)."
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
        # SemanticChunker has no max size — a long, uniform article can come back
        # as ONE huge chunk that would exceed the embedding token limit at Gold.
        # Re-split anything over max_chars with the recursive splitter.
        capped: list[str] = []
        for chunk in chunks:
            if len(chunk) <= self.max_chars:
                capped.append(chunk)
            else:
                capped.extend(self._fallback.split(chunk))
        return capped


def get_chunker() -> Chunker:
    """Return the configured inner chunking strategy.

    Controlled by the boolean ``config.SEMANTIC_CHUNKING`` (env
    ``TEAM5_SEMANTIC_CHUNKING``): ``True`` -> :class:`SemanticChunker`, ``False``
    (default) -> :class:`RecursiveChunker`. This is the SINGLE seam where the
    recursive/semantic choice is made — :class:`SectionAwareChunker` and
    ``silver.py`` are unchanged regardless of the toggle.
    """
    return SemanticChunker() if config.SEMANTIC_CHUNKING else RecursiveChunker()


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
