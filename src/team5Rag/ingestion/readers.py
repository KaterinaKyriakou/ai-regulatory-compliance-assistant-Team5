import fitz
from xml.etree import ElementTree
from abc import ABC, abstractmethod
from pathlib import Path
from html.parser import HTMLParser
from docx import Document
import json
import os
# from src.team5Rag.core.domain import parse_pdf_date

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

        text_parts: list[str] = []

        for page in doc:
            text = page.get_text("text")
            if text and text.strip():
                text_parts.append(text.strip())

        full_text = "\n\n".join(text_parts)

        if not full_text.strip():
            return []

        return [
            {
                "text": full_text.strip(),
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
                        "format": pdf_metadata.get("format") or None,
                        "author": pdf_metadata.get("author") or None,
                        "creator": pdf_metadata.get("creator") or None,
                        "producer": pdf_metadata.get("producer") or None,
                        "creation_date": parse_date(pdf_metadata.get("creationDate")),
                        "raw_creation_date": pdf_metadata.get("creationDate") or None,
                        "modified_date": parse_date(pdf_metadata.get("modDate")),
                        "raw_modified_date": pdf_metadata.get("modDate") or None,
                    },
                },
            }
        ]
 
 
class XmlReader(DocumentReader):
    supported_suffixes = (".xml",)

    def read(self, path: Path) -> list[dict[str, object]]:
        pages = []
        filename = os.path.basename(path)

        tree = ElementTree.parse(path)
        root = tree.getroot()

        metadata = self._extract_metadata(root)

        text = " ".join(
            value.strip()
            for value in root.itertext()
            if value and value.strip()
        )

        pages.append(
            {
                "text": text.strip(),
                "metadata": {
                    "source": {
                        "source_file": filename,
                    },
                    "document": {
                        "title": metadata.get("title"),
                        "issuing_authority": metadata.get("issuing_authority"),
                        "publication_date": parse_date(metadata.get("publication_date")),
                    },
                    "pipeline": {
                        "format": ".xml",
                        "author": metadata.get("author"),
                        "creator": metadata.get("creator"),
                        "producer": None,
                        "creation_date": parse_date(metadata.get("creation_date")),
                        "raw_creation_date": metadata.get("raw_creation_date"),
                        "modified_date": parse_date(metadata.get("modified_date")),
                        "raw_modified_date": metadata.get("raw_modified_date"),
                    },
                },
            }
        )

        return pages

    def _extract_metadata(self, root: ElementTree.Element) -> dict[str, object]:
        metadata = {
            "title": None,
            "issuing_authority": None,
            "publication_date": None,
            "author": None,
            "creator": None,
            "creation_date": None,
            "raw_creation_date": None,
            "modified_date": None,
            "raw_modified_date": None,
        }

        tag_map = {
            "title": "title",
            "dc:title": "title",
            "creator": "creator",
            "dc:creator": "creator",
            "author": "author",
            "publisher": "issuing_authority",
            "authority": "issuing_authority",
            "date": "publication_date",
            "publicationdate": "publication_date",
            "publication_date": "publication_date",
            "created": "creation_date",
            "creationdate": "creation_date",
            "modified": "modified_date",
            "modifieddate": "modified_date",
        }

        for elem in root.iter():
            tag = self._clean_tag(elem.tag)
            value = elem.text.strip() if elem.text and elem.text.strip() else None

            if not value:
                continue

            key = tag_map.get(tag)

            if key and metadata.get(key) is None:
                metadata[key] = value

        metadata["raw_creation_date"] = metadata["creation_date"]
        metadata["raw_modified_date"] = metadata["modified_date"]

        if metadata["issuing_authority"] is None:
            metadata["issuing_authority"] = metadata.get("author") or metadata.get("creator")

        return metadata

    def _clean_tag(self, tag: str) -> str:
        return tag.split("}")[-1].lower().replace("-", "").replace("_", "")
    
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
        return pages
    
class DocxReader(DocumentReader):
    supported_suffixes = ('.docx',)

    def read(self, path: Path) -> list[dict[str, str | int]]:
        pages = []
        filename = os.path.basename(path)
        document = Document(str(path))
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
                        "format": '.docx',
                        "author": props.author or None,
                        "creator": props.author or None,
                        "producer": None,
                        "creation_date": parse_date(props.created),
                        "raw_creation_date": props.created,
                        "modified_date": parse_date(props.modified),
                        "raw_modified_date": props.modified,
                    },
                },
            }
        )

        return pages
    
class JsonReader(DocumentReader):
    supported_suffixes = (".json",)

    def read(self, path: Path) -> list[dict[str, object]]:
        filename = os.path.basename(path)

        data = json.loads(
            Path(path).read_text(encoding="utf-8-sig")
        )

        text = self._extract_text(data)

        pages = [
            {
                "text": text.strip(),
                "metadata": {
                    "source": {
                        "source_file": filename,
                        "celex_id": data.get("celex_id"),
                        "source_url": data.get("source_url"),
                        "language": data.get("language"),
                    },
                    "document": {
                        "title": data.get("title"),
                        "issuing_authority": data.get("issuing_authority"),
                        "publication_date": data.get("publication_date"),
                        "regulation_category": data.get("regulation_category"),
                        "document_version": data.get("document_version"),
                        "compliance_domain": data.get("compliance_domain"),
                    },
                    "pipeline": {
                        "format": ".json",
                        "author": None,
                        "creator": data.get("metadata", {}).get("source_system"),
                        "producer": None,
                        "creation_date": parse_date(data.get("metadata", {}).get("download_timestamp")),
                        "raw_creation_date": data.get("metadata", {}).get("download_timestamp"),
                        "modified_date": parse_date(data.get("metadata", {}).get("last_modified_timestamp")),
                        "raw_modified_date": data.get("metadata", {}).get("last_modified_timestamp"),
                        "content_hash": data.get("metadata", {}).get("content_hash"),
                    },
                },
            }
        ]

        return pages

    def _extract_text(self, data: dict) -> str:
        parts = []

        if data.get("title"):
            parts.append(data["title"])

        for article in data.get("articles", []):
            article_number = article.get("article_number")
            article_title = article.get("title")
            article_text = article.get("text")

            if article_number:
                parts.append(f"Article {article_number}")

            if article_title:
                parts.append(article_title)

            if article_text:
                parts.append(article_text)

        return "\n\n".join(parts)

class DocumentLoader:
    def __init__(self, readers: list[DocumentReader] | None = None) -> None:
        self.readers = readers or [
            JsonReader(),
            XmlReader(),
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
