from datetime import datetime
from dataclasses import asdict, dataclass, fields
from abc import ABC, abstractmethod


def parse_pdf_date(date_str: str) -> datetime | None:
    if not date_str:
        return None

    if date_str.startswith("D:"):
        date_str = date_str[2:]

        # D:20160502113414+02'00
        if "+" in date_str:
            date_str = date_str.replace("'", "")
            return datetime.strptime(
                date_str,
                "%Y%m%d%H%M%S%z"
            )

        # D:20160502113414
        return datetime.strptime(
            date_str,
            "%Y%m%d%H%M%S"
        )

    return None

def update_dataclass(target, source) -> None:
    for field in fields(target):
        value = getattr(source, field.name)
        if value is not None:
            setattr(target, field.name, value)


@dataclass
class SourceMetadata:
    source_file: str | None = None
    source_system: str | None = None
    source_url: str | None = None
    celex_id: str | None = None


@dataclass
class DocumentMetadata:
    title: str | None = None
    issuing_authority: str | None = None
    publication_date: datetime | None = None
    regulation_category: str | None = None
    document_version: str | None = None
    compliance_domain: str | None = None


@dataclass
class PipelineMetadata:
    format: str | None = None
    author: str | None = None
    creator: str | None = None
    producer: str | None = None
    creation_date: datetime | None = None
    raw_creation_date: str | None = None
    modified_date: datetime | None = None
    raw_modified_date: str | None = None
    download_timestamp: datetime | None = None
    file_size: int | None = None
    content_hash: str | None = None


@dataclass
class Metadata:
    source: SourceMetadata
    document: DocumentMetadata
    pipeline: PipelineMetadata

    @classmethod
    def empty(cls) -> "Metadata":
        return cls(
            source=SourceMetadata(),
            document=DocumentMetadata(),
            pipeline=PipelineMetadata(),
        )

    @classmethod
    def from_dict(cls, data: dict) -> "Metadata":
        metadata = data.get("metadata", data)

        return cls(
            source=SourceMetadata(**metadata.get("source", {})),
            document=DocumentMetadata(**metadata.get("document", {})),
            pipeline=PipelineMetadata(**metadata.get("pipeline", {})),
        )

    def merge_from(self, other: "Metadata") -> None:
        update_dataclass(self.source, other.source)
        update_dataclass(self.document, other.document)
        update_dataclass(self.pipeline, other.pipeline)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Document:
    text: str
    metadata: Metadata

    @classmethod
    def from_dict(cls, data: dict) -> "Document":
        return cls(
            text=data.get("text", ""),
            metadata=Metadata.from_dict(data),
        )

    def merge_from(self, other: "Document") -> None:
        if other.text:
            self.text = other.text

        self.metadata.merge_from(other.metadata)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "metadata": self.metadata.to_dict(),
        }
    
class MetadataHandler:
    def __init__(self,
                 downloader_results: list[dict] | None = None,
                 parser_results: list[dict] | None = None) -> None:
        self.downloader_results = downloader_results or []
        self.parser_results = parser_results or []

    def merge_metadata(self) -> list[dict]:

        parsed_docs = {
            Document.from_dict(d).metadata.source.source_file: Document.from_dict(d)
            for d in self.parser_results
        }

        if self.downloader_results:
            downloaded_docs = {
            Document.from_dict(d).metadata.source.source_file: Document.from_dict(d)
            for d in self.downloader_results
            }

            for parsed_dict in self.parser_results:
                parsed_doc = Document.from_dict(parsed_dict)
                source_file = parsed_doc.metadata.source.source_file
                if source_file in downloaded_docs:
                    downloaded_docs[source_file].merge_from(parsed_doc)
                else:
                    downloaded_docs[source_file] = parsed_doc
        else:
            downloaded_docs = parsed_docs

        return [doc.to_dict() for doc in downloaded_docs.values()]
