"""
silver.py — Silver layer (parse, chunk, enrich, deduplicate).

Reads Bronze, parses each document via the Parser classes, chunks it with
SectionAwareChunker (Article-N split + a recursive/semantic inner strategy),
enriches each chunk with provenance metadata, deduplicates on a content hash,
and writes ``...team5.silver_document_chunks``. The parse/chunk work runs
distributed via Spark ``mapInPandas``, but the logic lives in the reusable
Parser/Chunker classes so it can also be exercised directly.
"""

from __future__ import annotations

import logging
import re
from hashlib import sha256

from team5Rag.databricks import config
from team5Rag.databricks.chunkers import SectionAwareChunker
from team5Rag.databricks.parsers import DocumentParser

logger = logging.getLogger(__name__)

# Inline article references, for the article_references metadata list.
_ARTICLE_REFERENCE = re.compile(r"\bArticle\s+\d+[a-z]?\b")

# Reusable per-process singletons (one per driver / per executor).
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
        _CHUNKER = SectionAwareChunker()
    return _CHUNKER


def extract_article_references(text: str) -> list[str]:
    """Return the sorted unique set of ``Article N`` references in text."""
    refs = {m.group(0).strip() for m in _ARTICLE_REFERENCE.finditer(text)}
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
    """Hash of the chunk text, used for deduplication."""
    return sha256(content.strip().lower().encode("utf-8")).hexdigest()


def build_chunks_for_document(bronze_row: dict) -> list[dict]:
    """Turn one Bronze row into a list of enriched Silver chunk rows (no Spark)."""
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
        for chunk in chunker.chunk(page["text"]):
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
    """mapInPandas function: parse+chunk a partition of Bronze rows on executors."""
    import pandas as pd

    for batch in pdf_iter:
        out_rows: list[dict] = []
        for bronze_row in batch.to_dict("records"):
            out_rows.extend(build_chunks_for_document(bronze_row))
        yield pd.DataFrame(out_rows, columns=[f.name for f in silver_schema().fields])


def ensure_silver_table(spark) -> None:
    """Create the Silver Delta table from the schema if it does not exist."""
    (
        spark.createDataFrame([], schema=silver_schema())
        .write.format("delta")
        .mode("ignore")
        .saveAsTable(config.SILVER_TABLE)
    )
    # saveAsTable ignores the comment option, so set it explicitly (idempotent).
    spark.sql(
        f"COMMENT ON TABLE {config.SILVER_TABLE} IS "
        f"'Team5 medallion SILVER: parsed/chunked/enriched regulatory chunks'"
    )


def transform_silver(spark=None, distributed: bool = True) -> int:
    """Read Bronze, produce deduplicated enriched chunks, write Silver.

    ``distributed=True`` runs parse/chunk on executors via ``mapInPandas``;
    ``False`` collects to the driver (local dry-run). Returns the chunk count.
    """
    spark = spark or config.get_spark()
    bronze_df = spark.read.table(config.BRONZE_TABLE)

    if distributed:
        chunks_df = bronze_df.mapInPandas(_chunk_partition, schema=silver_schema())
    else:
        rows: list[dict] = []
        for bronze_row in (r.asDict() for r in bronze_df.collect()):
            rows.extend(build_chunks_for_document(bronze_row))
        chunks_df = spark.createDataFrame(rows, schema=silver_schema())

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
