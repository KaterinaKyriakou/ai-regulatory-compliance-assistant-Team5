"""
parsers.py — document parsers (class-based, pluggable).

DocumentParser dispatches raw bytes to a format-specific Parser subclass
(PDF/DOCX/HTML/text), each returning ``[{page_number, text}]``. Used by the
Silver layer, driver-side and on Spark executors, so it depends only on
pyproject libraries (pymupdf, python-docx) plus the standard library.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"[ \t ]+")


def clean_text(text: str | None) -> str:
    """Collapse intra-line whitespace, trim each line, and drop blank lines."""
    if not text:
        return ""
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class Parser(ABC):
    """Parses one family of file types into ``[{page_number, text}]`` dicts."""

    file_types: frozenset[str] = frozenset()

    def can_parse(self, file_type: str) -> bool:
        return (file_type or "").lower().lstrip(".") in self.file_types

    @abstractmethod
    def parse(self, raw_content: bytes) -> list[dict]:
        ...


class PdfParser(Parser):
    """PDF -> text per page via PyMuPDF (fitz)."""

    file_types = frozenset({"pdf"})

    def parse(self, raw_content: bytes) -> list[dict]:
        import fitz

        pages: list[dict] = []
        with fitz.open(stream=raw_content, filetype="pdf") as doc:
            for page_number, page in enumerate(doc, start=1):
                text = clean_text(page.get_text("text"))
                if text:
                    pages.append({"page_number": page_number, "text": text})
        return pages


class DocxParser(Parser):
    """DOCX -> a single page of paragraph text (python-docx)."""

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
    """JSON / XML / plain bytes -> a single UTF-8 text page; also the fallback."""

    file_types = frozenset({"json", "xml", "txt"})

    def parse(self, raw_content: bytes) -> list[dict]:
        text = clean_text(raw_content.decode("utf-8-sig", errors="ignore"))
        return [{"page_number": 1, "text": text}] if text else []


class DocumentParser:
    """Dispatches raw bytes to the right Parser by file type; unknown -> TextParser."""

    def __init__(self, parsers: list[Parser] | None = None, fallback: Parser | None = None) -> None:
        self._parsers = parsers or [PdfParser(), DocxParser(), HtmlParser(), TextParser()]
        self._fallback = fallback or TextParser()

    def parse(self, file_type: str, raw_content: bytes) -> list[dict]:
        for parser in self._parsers:
            if parser.can_parse(file_type):
                return parser.parse(raw_content)
        logger.warning("Unsupported file_type %r; treating as plain text", file_type)
        return self._fallback.parse(raw_content)
