import fitz
from xml.etree import ElementTree
from abc import ABC, abstractmethod
from pathlib import Path
from html.parser import HTMLParser
from docx import Document
import json
import os
from src.team5Rag.core.domain import parse_pdf_date

"""
Source Metadata
    Issuing authority
    Publication date
    Document version
    Source provenance information
Document Metadata
    Regulation title
    Regulation category
    Article references
    Compliance domain
"""



class DocumentReader():
    supported_suffixes: tuple[str, ...] = ()

    def can_read(self, path: Path) -> bool:
        return Path(path).suffix.lower() in self.supported_suffixes

    @abstractmethod
    def read(self, path:Path) -> list[dict[str, int, str | int]]: ...


class PdfReader(DocumentReader):
    supported_suffixes = (".pdf",)

    def read(self, path: Path) -> list[dict[str, object]]:
        doc = fitz.open(path)
        pdf_metadata = doc.metadata or {}
        filename = os.path.basename(path)

        pages = []

        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text")

            if text and text.strip():
                pages.append(
                    {
                        "text": text.strip(),
                        "metadata": {
                            "source": {
                                "source_file": filename,
                            },
                            "document": {
                                "title": pdf_metadata.get("title") or None,
                                "issuing_authority": None,
                                "publication_date": None,
                            },
                            "pipeline": {
                                "page_number": page_number,
                                "format": pdf_metadata.get("format") or None,
                                "author": pdf_metadata.get("author") or None,
                                "creator": pdf_metadata.get("creator") or None,
                                "producer": pdf_metadata.get("producer") or None,
                                "creation_date": parse_pdf_date(pdf_metadata.get("creationDate")),
                                "raw_creation_date": pdf_metadata.get("creationDate") or None,
                                "modified_date": parse_pdf_date(pdf_metadata.get("modDate")),
                                "raw_modified_date": pdf_metadata.get("modDate") or None,
                            },
                        },
                    }
                )

        return pages
    

class MyHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.metadata: dict[str, str] = {}
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)

        if tag == "title":
            self._in_title = True

        if tag == "meta":
            key = (
                attrs_dict.get("name")
                or attrs_dict.get("property")
                or attrs_dict.get("http-equiv")
            )
            value = attrs_dict.get("content")

            if key and value:
                self.metadata[key] = value

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        clean = data.strip()

        if not clean:
            return

        if self._in_title:
            self.metadata["title"] = clean
        else:
            self.parts.append(clean)

class HtmlReader(DocumentReader):
    supported_suffixes = ('.html', '.htm')

    def read(self, path: Path) -> list[dict[str, str | int]]:
        pages = []
        filename = os.path.basename(path)
        parser = MyHtmlParser()
        page_number = 1
        data = path.read_text(encoding="utf-8-sig", errors="ignore")
        parser.feed(data)

        text = " ".join(parser.parts)

        pages.append({
            "text": text,
            "metadata": {
                "source": {
                    "source_file": filename,
                },
                "document": {
                    "title": (
                        parser.metadata.get("title")
                        or parser.metadata.get("DC.title")
                        or None
                    ),
                    "issuing_authority": (
                        parser.metadata.get("author")
                        or parser.metadata.get("DC.creator")
                        or None
                    ),
                    "publication_date": None,
                },
                "pipeline": {
                    "page_number": page_number,
                    "format": ".html",
                    "author": (
                        parser.metadata.get("author")
                        or parser.metadata.get("DC.creator")
                        or None
                    ),
                    "creator": None,
                    "producer": None,
                    "creation_date": None,
                    "raw_creation_date": None,
                    "modified_date": None,
                    "raw_modified_date": None,
                },
            }
                    })
        return parser.metadata
    
class DocxReader(DocumentReader):
    supported_suffixes = ('.docx',)

    def read(self, path: Path) -> list[dict[str, str | int]]:
        pages = []
        filename = os.path.basename(path)
        document = Document(str(path))
        page_number = 1
        props = document.core_properties
        text = " ".join(
                paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
            )

        pages.append(
            {
                "text": text.strip(),
                "metadata": {
                    "source": {
                        "source_file": filename,
                    },
                    "document": {
                        "title": props.title or None,
                        "issuing_authority": None,
                        "publication_date": None,
                    },
                    "pipeline": {
                        "page_number": page_number,
                        "format": '.docx',
                        "author": props.author or None,
                        "creator": props.author or None,
                        "producer": None,
                        "creation_date": props.created,
                        "raw_creation_date": props.created,
                        "modified_date": props.modified,
                        "raw_modified_date": props.modified,
                    },
                },
            }
        )

        return pages
    
# class JsonReader(DocumentReader):
#     supported_suffixes = (".json",)

#     def read(self, path: Path) -> list[dict[str, str | int]]:
#         payload = json.loads(path.read_text(encoding="utf-8-sig"))
#         text=json.dumps(payload, ensure_ascii=False, indent=2)        
#         pages = []
#         filename = os.path.basename(path)
#         source = SourceDocument.from_path(path, source_type="json")
#         return text


class DocumentLoader:
    def __init__(self, readers: list[DocumentReader] | None = None) -> None:
        self.readers = readers or [
            # TextReader(),
            # JsonReader(),
            # XmlReader(),
            HtmlReader(),
            PdfReader(),
            DocxReader(),
        ]

    def load(self, source_path: Path) -> list[dict[str, str | int]]:
        pages: list[dict[str, str | int]] = []
        for file_path in self._discover_files(source_path):
            reader = self._reader_for(file_path)
            if reader is not None:
                pages.extend(reader.read(file_path))
        return pages

    def _discover_files(self, source_path: Path) -> list[Path]:
        if source_path.is_file():
            return [source_path]
        return sorted(path for path in source_path.rglob("*") if path.is_file())

    def _reader_for(self, path: Path) -> DocumentReader | None:
        return next((reader for reader in self.readers if reader.can_read(path)), None)