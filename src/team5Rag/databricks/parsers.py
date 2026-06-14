"""
parsers.py  —  DOCUMENT PARSERS  (class-based, pluggable)
========================================================

Turns raw document bytes into clean, page-tagged text. Each format is a
:class:`Parser` subclass that shares one interface (``bytes -> [{page_number,
text}]``); :class:`DocumentParser` dispatches to the right one by file type.

Why classes instead of an ``if file_type == ...`` chain: the formats share a
contract but differ in implementation — textbook polymorphism. Adding a new
format is a new ``Parser`` subclass, not an edit to a growing dispatcher, and
each parser is independently testable.

Used by the Silver layer (``silver.py``) both driver-side (local dry-run) and on
Spark executors under ``mapInPandas``, so it depends only on libraries declared
in ``pyproject`` (pymupdf, python-docx) plus the standard library.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

# Collapses runs of whitespace introduced by PDF extraction.
_WHITESPACE = re.compile(r"[ \t ]+")


def clean_text(text: str | None) -> str:
    """Normalise whitespace produced by document extraction.

    Collapses intra-line whitespace, trims each line, and drops blank lines so a
    chunk is dense text rather than a sea of extraction artefacts.
    """
    if not text:
        return ""
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class Parser(ABC):
    """Parses one family of file types into ``[{page_number, text}]`` dicts."""

    #: file-type tokens (lower-case, no leading dot) this parser handles.
    file_types: frozenset[str] = frozenset()

    def can_parse(self, file_type: str) -> bool:
        return (file_type or "").lower().lstrip(".") in self.file_types

    @abstractmethod
    def parse(self, raw_content: bytes) -> list[dict]:
        """Return a list of ``{page_number, text}`` dicts (one per logical page)."""
        ...


class PdfParser(Parser):
    """PDF -> text per page via PyMuPDF (fitz), reading from an in-memory stream."""

    file_types = frozenset({"pdf"})

    def parse(self, raw_content: bytes) -> list[dict]:
        import fitz  # PyMuPDF — already a project dependency

        pages: list[dict] = []
        with fitz.open(stream=raw_content, filetype="pdf") as doc:
            for page_number, page in enumerate(doc, start=1):
                text = clean_text(page.get_text("text"))
                if text:
                    pages.append({"page_number": page_number, "text": text})
        return pages


class DocxParser(Parser):
    """DOCX -> a single logical page of paragraph text (python-docx)."""

    file_types = frozenset({"docx"})

    def parse(self, raw_content: bytes) -> list[dict]:
        from io import BytesIO

        from docx import Document

        document = Document(BytesIO(raw_content))
        text = clean_text("\n".join(p.text for p in document.paragraphs if p.text.strip()))
        return [{"page_number": 1, "text": text}] if text else []


class HtmlParser(Parser):
    """HTML -> visible text (stdlib HTMLParser, skipping script/style)."""

    file_types = frozenset({"html", "htm"})

    def parse(self, raw_content: bytes) -> list[dict]:
        from html.parser import HTMLParser

        class _TextExtractor(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.parts: list[str] = []
                self._skip = False

            def handle_starttag(self, tag, attrs):
                if tag in {"script", "style"}:
                    self._skip = True

            def handle_endtag(self, tag):
                if tag in {"script", "style"}:
                    self._skip = False

            def handle_data(self, data):
                if not self._skip and data.strip():
                    self.parts.append(data.strip())

        parser = _TextExtractor()
        parser.feed(raw_content.decode("utf-8-sig", errors="ignore"))
        text = clean_text(" ".join(parser.parts))
        return [{"page_number": 1, "text": text}] if text else []


class TextParser(Parser):
    """JSON / XML / plain bytes -> a single UTF-8 text page (kept whole).

    Also the graceful fallback for unrecognised file types.
    """

    file_types = frozenset({"json", "xml", "txt"})

    def parse(self, raw_content: bytes) -> list[dict]:
        text = clean_text(raw_content.decode("utf-8-sig", errors="ignore"))
        return [{"page_number": 1, "text": text}] if text else []


class DocumentParser:
    """Dispatches raw bytes to the right :class:`Parser` by file type.

    Unknown types fall back to :class:`TextParser` (plain-text decode) so an
    unexpected extension degrades gracefully instead of dropping the document.
    """

    def __init__(self, parsers: list[Parser] | None = None, fallback: Parser | None = None) -> None:
        self._parsers = parsers or [PdfParser(), DocxParser(), HtmlParser(), TextParser()]
        self._fallback = fallback or TextParser()

    def parse(self, file_type: str, raw_content: bytes) -> list[dict]:
        """Parse ``raw_content`` into ``[{page_number, text}]`` based on ``file_type``."""
        for parser in self._parsers:
            if parser.can_parse(file_type):
                return parser.parse(raw_content)
        logger.warning("Unsupported file_type %r; treating as plain text", file_type)
        return self._fallback.parse(raw_content)
