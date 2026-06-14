"""
silver.py  —  SILVER LAYER  (parsed, chunked, enriched, deduplicated)
=====================================================================

Silver turns the raw Bronze documents into clean, retrieval-sized chunks with
rich metadata. It reads ``...team5.bronze_regulatory_documents``, and for each
document:

    1. PARSE     the raw bytes into clean text — delegated to the format-specific
       :class:`~team5Rag.databricks.parsers.Parser` classes (PyMuPDF for PDF,
       python-docx for DOCX, stdlib parsers for HTML/JSON/XML).
    2. CHUNK     using :class:`~team5Rag.databricks.chunkers.SectionAwareChunker`
       — split on ``Article N`` boundaries first, then a recursive inner strategy
       within each section so chunks stay self-contained and citeable.
    3. ENRICH    every chunk with metadata: regulation title, issuing authority,
       publication date, category, version, article references, compliance
       domain and full source provenance (carried from Bronze).
    4. DEDUPLICATE identical chunks via a content hash.
    5. WRITE     to ``...team5.silver_document_chunks``.

The heavy parse/chunk work runs **distributed** through Spark's ``mapInPandas``
(one pandas batch per partition) — PySpark, not a local pandas pipeline. The
parse/chunk logic lives in the reusable Parser/Chunker classes so it can also be
exercised directly (the local dry-run and unit checks).
"""

from __future__ import annotations

import logging
import re
from hashlib import sha256

from team5Rag.databricks import config
from team5Rag.databricks.chunkers import SectionAwareChunker
from team5Rag.databricks.parsers import DocumentParser

logger = logging.getLogger(__name__)

# Matches any inline article reference, for the article_references metadata list.
_ARTICLE_REFERENCE = re.compile(r"\bArticle\s+\d+[a-z]?\b")

# Reusable parser + chunker instances. One instance per process is reused across
# documents — efficient in driver mode and per-executor under mapInPandas.
_PARSER: DocumentParser | None = None
_CHUNKER: SectionAwareChunker | None = None


def _get_parser() -> DocumentParser:
    global _PARSER
    if _PARSER is None:
        _PARSER = DocumentParser()
    return _PARSER


def _get_chunker() -> SectionAwareChunker:
    global _CHUNKER
    if _CHUNKER is None:
        _CHUNKER = SectionAwareChunker()  # section-aware + recursive inner strategy
    return _CHUNKER


# =============================================================================
# Enrichment helpers (no Spark)
# =============================================================================
def parse_pages(file_type: str, raw_content: bytes) -> list[dict]:
    """Parse raw document bytes into a list of ``{page_number, text}`` dicts.

    Keeping page granularity lets us tag each chunk with a page number (useful
    for citations). Non-paginated formats (DOCX/HTML/JSON/XML) return a single
    logical page.
    """
    file_type = (file_type or "").lower().lstrip(".")

    if file_type == "pdf":
        return _parse_pdf(raw_content)
    if file_type == "docx":
        return _parse_docx(raw_content)
    if file_type in {"html", "htm"}:
        return _parse_html(raw_content)
    if file_type in {"json", "xml"}:
        return _parse_text_like(raw_content)

    logger.warning("Unsupported file_type %r; treating as plain text", file_type)
    return _parse_text_like(raw_content)


def _parse_pdf(raw_content: bytes) -> list[dict]:
    """Extract text per page with PyMuPDF (fitz), reading from an in-memory stream."""
    import fitz  # PyMuPDF — already a project dependency

    pages: list[dict] = []
    with fitz.open(stream=raw_content, filetype="pdf") as doc:
        for page_number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append({"page_number": page_number, "text": text})
    return pages


def _parse_docx(raw_content: bytes) -> list[dict]:
    """Extract paragraph text from a DOCX byte stream."""
    from io import BytesIO

    from docx import Document

    document = Document(BytesIO(raw_content))
    text = clean_text("\n".join(p.text for p in document.paragraphs if p.text.strip()))
    return [{"page_number": 1, "text": text}] if text else []


def _parse_html(raw_content: bytes) -> list[dict]:
    """Strip tags from HTML, keeping only visible text."""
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


def _parse_text_like(raw_content: bytes) -> list[dict]:
    """Decode JSON/XML/plain bytes as UTF-8 text (kept whole)."""
    text = clean_text(raw_content.decode("utf-8-sig", errors="ignore"))
    return [{"page_number": 1, "text": text}] if text else []


def clean_text(text: str | None) -> str:
    """Normalise whitespace produced by document extraction."""
    if not text:
        return ""
    # Collapse intra-line whitespace, trim each line, drop blank lines.
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


# =============================================================================
# Pure helpers (no Spark) — chunking + enrichment
# =============================================================================
def _split_into_sections(text: str) -> list[tuple[str | None, str]]:
    """Split regulatory text on ``Article N`` headers.

    Returns ``[(section_reference, section_text), ...]``. Text before the first
    article (recitals/preamble) is returned with ``section_reference=None``.
    Documents with no article headers yield a single ``(None, text)`` section.
    """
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


# def section_aware_chunks(text: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[dict]:
#     """Section-aware + recursive chunking of one page's text.

#     First splits on article boundaries (so a chunk rarely straddles two
#     articles), then applies LangChain's RecursiveCharacterTextSplitter within
#     each section to respect the configured size/overlap. Returns a list of
#     ``{section_reference, content}`` dicts.
#     """
#     from langchain_text_splitters import RecursiveCharacterTextSplitter

#     chunk_size = chunk_size or config.CHUNK_SIZE
#     chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
#     splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

#     chunks: list[dict] = []
#     for section_ref, section_text in _split_into_sections(text):
#         for piece in splitter.split_text(section_text):
#             piece = piece.strip()
#             if piece:
#                 chunks.append({"section_reference": section_ref, "content": piece})
#     return chunks

def semantic_chunks(text: str) -> list[dict]:
    """Semantic chunking — σπάει όπου αλλάζει το νόημα (βάσει embeddings)."""
    from langchain_experimental.text_splitter import SemanticChunker
    from langchain_openai import AzureOpenAIEmbeddings

    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=config.EMBEDDING_DEPLOYMENT,
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        dimensions=config.EMBEDDING_DIMENSIONS,
    )
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        # 70 = σπάει όταν το semantic distance είναι στο top 30% — περισσότερα, μικρότερα chunks
        breakpoint_threshold_amount=70,
    )
    docs = splitter.create_documents([text])
    return [
        {"section_reference": None, "content": doc.page_content}
        for doc in docs
        if doc.page_content.strip()
    ]


def section_aware_semantic_chunks(text: str) -> list[dict]:
    """Hybrid: Article boundaries πρώτα, semantic chunking μέσα σε κάθε section."""
    results = []
    for section_ref, section_text in _split_into_sections(text):
        # Μικρές sections (<= 1000 chars) κρατάμε ως έχουν
        if len(section_text) <= config.CHUNK_SIZE:
            if section_text.strip():
                results.append({"section_reference": section_ref, "content": section_text})
        else:
            # Μεγάλες sections → semantic chunking
            for chunk in semantic_chunks(section_text):
                chunk["section_reference"] = section_ref
                results.append(chunk)
    return results


def extract_article_references(text: str) -> list[str]:
    """Return the sorted unique set of ``Article N`` references mentioned in text."""
    refs = {m.group(0).strip() for m in _ARTICLE_REFERENCE.finditer(text)}
    # Sort by the numeric article value for stable, human-friendly ordering.
    return sorted(refs, key=lambda r: int(re.search(r"\d+", r).group()))


def celex_year(celex_id: str | None) -> str | None:
    """Derive a publication year from a CELEX id (e.g. 32016R0679 -> '2016')."""
    if celex_id and len(celex_id) >= 5 and celex_id[1:5].isdigit():
        return celex_id[1:5]
    return None


def _make_chunk_id(document_id: str, page_number: int, chunk_index: int, content: str) -> str:
    """Deterministic, collision-resistant chunk id (stable across re-runs)."""
    return sha256(f"{document_id}|{page_number}|{chunk_index}|{content[:120]}".encode("utf-8")).hexdigest()


def _content_hash(content: str) -> str:
    """Hash of the chunk text used purely for deduplication."""
    return sha256(content.strip().lower().encode("utf-8")).hexdigest()


def build_chunks_for_document(bronze_row: dict) -> list[dict]:
    """Turn one Bronze row (dict-like) into a list of enriched Silver chunk rows.

    Pure (no Spark): parses the raw bytes via the Parser classes and chunks via
    the SectionAwareChunker, then attaches provenance/enrichment from Bronze.
    """
    document_id = bronze_row["document_id"]
    raw_content = bronze_row["raw_content"]
    if isinstance(raw_content, (bytearray, memoryview)):
        raw_content = bytes(raw_content)

    publication_date = celex_year(bronze_row.get("celex_id"))
    parser = _get_parser()
    chunker = _get_chunker()

    rows: list[dict] = []
    chunk_index = 0
    for page in parser.parse(bronze_row.get("file_type"), raw_content):
        page_number = page["page_number"]
        # for chunk in section_aware_chunks(page["text"]):
        for chunk in section_aware_semantic_chunks(page["text"]):
            content = chunk["content"]
            rows.append(
                {
                    "chunk_id": _make_chunk_id(document_id, page_number, chunk_index, content),
                    "document_id": document_id,
                    "content": content,
                    "content_hash": _content_hash(content),
                    "chunk_index": chunk_index,
                    "page_number": page_number,
                    "section_reference": chunk["section_reference"],
                    "article_references": extract_article_references(content),
                    "char_count": len(content),
                    # --- enrichment / provenance (carried from Bronze) ---
                    "regulation_title": bronze_row.get("regulation_title"),
                    "issuing_authority": bronze_row.get("source_authority"),
                    "publication_date": publication_date,
                    "regulation_category": bronze_row.get("regulation_category"),
                    "compliance_domain": bronze_row.get("compliance_domain"),
                    "document_version": bronze_row.get("document_version"),
                    "source_url": bronze_row.get("source_url"),
                    "source_file": bronze_row.get("file_name"),
                    "file_type": bronze_row.get("file_type"),
                    "celex_id": bronze_row.get("celex_id"),
                    "language": bronze_row.get("language"),
                }
            )
            chunk_index += 1
    return rows


# =============================================================================
# Spark schema + wiring
# =============================================================================
def silver_schema():
    """Explicit Spark schema for the Silver table / mapInPandas output."""
    from pyspark.sql.types import (
        ArrayType,
        IntegerType,
        StringType,
        StructField,
        StructType,
    )

    return StructType(
        [
            StructField("chunk_id", StringType()),
            StructField("document_id", StringType()),
            StructField("content", StringType()),
            StructField("content_hash", StringType()),
            StructField("chunk_index", IntegerType()),
            StructField("page_number", IntegerType()),
            StructField("section_reference", StringType()),
            StructField("article_references", ArrayType(StringType())),
            StructField("char_count", IntegerType()),
            StructField("regulation_title", StringType()),
            StructField("issuing_authority", StringType()),
            StructField("publication_date", StringType()),
            StructField("regulation_category", StringType()),
            StructField("compliance_domain", StringType()),
            StructField("document_version", StringType()),
            StructField("source_url", StringType()),
            StructField("source_file", StringType()),
            StructField("file_type", StringType()),
            StructField("celex_id", StringType()),
            StructField("language", StringType()),
        ]
    )


def _chunk_partition(pdf_iter):
    """mapInPandas function: parse+chunk a partition of Bronze rows.

    Receives an iterator of pandas DataFrames (Bronze rows) and yields pandas
    DataFrames of Silver chunk rows. Runs on Spark executors.
    """
    import pandas as pd

    for batch in pdf_iter:
        out_rows: list[dict] = []
        for bronze_row in batch.to_dict("records"):
            out_rows.extend(build_chunks_for_document(bronze_row))
        # Always yield a frame with the right columns, even when empty.
        yield pd.DataFrame(out_rows, columns=[f.name for f in silver_schema().fields])


def ensure_silver_table(spark) -> None:
    """Create the Silver Delta table from the schema if it does not exist."""
    (
        spark.createDataFrame([], schema=silver_schema())
        .write.format("delta")
        .mode("ignore")
        .saveAsTable(config.SILVER_TABLE)
    )
    # NB: `.option("comment", ...)` is silently ignored on saveAsTable, so set
    # the table comment explicitly (idempotent) to match the Bronze table.
    spark.sql(
        f"COMMENT ON TABLE {config.SILVER_TABLE} IS "
        f"'Team5 medallion SILVER: parsed/chunked/enriched regulatory chunks'"
    )


def transform_silver(spark=None, distributed: bool = True) -> int:
    """Read Bronze, produce deduplicated enriched chunks, write Silver.

    Parameters
    ----------
    distributed:
        ``True`` (default) runs the parse/chunk work on executors via
        ``mapInPandas`` (production path; the cluster must have pymupdf/
        python-docx — they are in pyproject and installed by the bundle).
        ``False`` collects Bronze to the driver and chunks there — handy for a
        local dry-run where only the driver has the parsing libraries.

    Returns the number of (deduplicated) chunk rows written to Silver.
    """
    spark = spark or config.get_spark()
    bronze_df = spark.read.table(config.BRONZE_TABLE)

    if distributed:
        chunks_df = bronze_df.mapInPandas(_chunk_partition, schema=silver_schema())
    else:
        # Driver-side path: build rows in Python, then back into Spark for the write.
        rows: list[dict] = []
        for bronze_row in (r.asDict() for r in bronze_df.collect()):
            rows.extend(build_chunks_for_document(bronze_row))
        chunks_df = spark.createDataFrame(rows, schema=silver_schema())

    # Deduplicate identical chunk text (e.g. repeated headers/footers).
    deduped_df = chunks_df.dropDuplicates(["content_hash"])

    ensure_silver_table(spark)
    deduped_df.createOrReplaceTempView("_silver_updates")
    spark.sql(
        f"""
        MERGE INTO {config.SILVER_TABLE} AS target
        USING _silver_updates AS source
          ON target.chunk_id = source.chunk_id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
        """
    )

    written = spark.read.table(config.SILVER_TABLE).count()
    logger.info("Silver layer complete: %s now holds %d chunks", config.SILVER_TABLE, written)
    return written


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    transform_silver()
