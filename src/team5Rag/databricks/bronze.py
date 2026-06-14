"""
bronze.py  —  BRONZE LAYER  (raw ingestion)
===========================================

Bronze is the *raw landing* layer of the medallion architecture. It stores
documents **as-is** so every downstream transform is reproducible from a single
immutable source of truth.

Flow (mirrors examples/ex1.py + ex2.py, adapted to write Delta):

    1. DOWNLOAD  each configured source locally (EUR-Lex by CELEX, or a direct
       URL). Per the brief, downloading is the *only* step that stays local.
    2. UPLOAD    the raw bytes to the Unity Catalog Volume
       (/Volumes/accenture2026dbcks/team5/data) so the binary lives in the lake.
    3. REGISTER  one row per document into the Delta table
       ``accenture2026dbcks.team5.bronze_regulatory_documents`` capturing the
       raw bytes + provenance metadata (source URL, authority, file type,
       ingestion timestamp, ...).

Re-running is safe: the write is a Delta ``MERGE`` keyed on ``document_id``,
so an existing document is refreshed in place rather than duplicated.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import requests

from team5Rag.databricks import config
from team5Rag.databricks.sources import RegulatorySource, get_default_sources

logger = logging.getLogger(__name__)

# EUR-Lex CELEX download endpoint (see examples/ex1.py).
_EURLEX_URL = "https://eur-lex.europa.eu/legal-content/{lang}/TXT/PDF/?uri=CELEX:{celex}"
# Browser-like headers: EUR-Lex throttles non-browser User-Agents with HTTP 202.
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
# How many times to retry a 202 (async-generation) response before giving up.
_DOWNLOAD_RETRIES = 3

# Explicit Bronze schema. Declaring it (rather than inferring) keeps the table
# contract stable across runs and makes the binary column unambiguous.
_BRONZE_DDL_COLUMNS = """
    document_id          STRING  COMMENT 'Stable business key (e.g. GDPR, DORA)',
    source_url           STRING  COMMENT 'Where the document was fetched from',
    source_authority     STRING  COMMENT 'Issuing authority: EUR-Lex / EBA / ECB / ESMA ...',
    celex_id             STRING  COMMENT 'EUR-Lex CELEX id when applicable',
    file_name            STRING  COMMENT 'Landing-zone filename in the Volume',
    file_type            STRING  COMMENT 'pdf / docx / html / json / xml',
    language             STRING  COMMENT 'ISO language code of the document',
    regulation_title     STRING  COMMENT 'Human-readable regulation title',
    regulation_category  STRING  COMMENT 'Regulation / Directive / Guideline ...',
    compliance_domain    STRING  COMMENT 'Business compliance domain',
    document_version     STRING  COMMENT 'Document version label when known',
    volume_path          STRING  COMMENT 'Absolute path of the raw file in the UC Volume',
    raw_content          BINARY  COMMENT 'Raw, unprocessed document bytes',
    content_size_bytes   BIGINT  COMMENT 'Size of raw_content in bytes',
    ingestion_timestamp  TIMESTAMP COMMENT 'UTC time the row was ingested'
"""


def get_workspace_client(profile: str | None = None):
    """Return a Databricks ``WorkspaceClient`` for Volume file operations.

    On a Databricks cluster ambient auth works with no profile. Locally we use
    the configured ~/.databrickscfg auth profile (``config.DATABRICKS_PROFILE``;
    "train16" in this workspace, override via DATABRICKS_CONFIG_PROFILE) — unless
    explicit ``DATABRICKS_HOST`` + ``DATABRICKS_TOKEN`` are set, in which case the
    SDK reads them from the environment (headless, no browser needed).
    """
    from databricks.sdk import WorkspaceClient

    # Inside Databricks (ambient auth) or when explicit host+token are present
    # (headless — server/CI/container), let the SDK read credentials from the env.
    if os.getenv("DATABRICKS_RUNTIME_VERSION") or (os.getenv("DATABRICKS_HOST") and os.getenv("DATABRICKS_TOKEN")):
        return WorkspaceClient()
    return WorkspaceClient(profile=profile or config.DATABRICKS_PROFILE)


# --- Step 1: acquire bytes (local file or remote download) -------------------
def _validate_payload(source: RegulatorySource, content: bytes, status_code: int) -> None:
    """Raise if a downloaded payload is empty, a WAF challenge, or not the expected type.

    This guards the Bronze table from being poisoned with junk — a failed
    download must abort *this* source, not write a 0-byte / HTML-challenge row
    that crashes the Silver parser downstream.
    """
    if not content:
        raise RuntimeError(f"{source.document_id}: download returned an empty body (HTTP {status_code}).")

    head = content[:4096].lower()
    if status_code == 202 or b"awswaf" in head or b"challenge-container" in head:
        raise RuntimeError(
            f"{source.document_id}: EUR-Lex returned an anti-bot (AWS WAF) JavaScript challenge "
            f"(HTTP {status_code}). Headless download is blocked — download the PDF in a browser "
            f"and ingest it via local_path / sources_from_directory()."
        )
    if source.file_type == "pdf" and not content.startswith(b"%PDF"):
        raise RuntimeError(
            f"{source.document_id}: expected a PDF but the payload is not (first bytes {content[:8]!r})."
        )


def download_source(source: RegulatorySource) -> bytes:
    """Acquire one configured source's raw bytes (local file or remote download).

    This is the only part of the pipeline that runs locally — the brief keeps
    downloading local, then ships the bytes to Databricks. A local file
    (``local_path``) is the robust path; CELEX/URL downloads are best-effort and
    raise a clear error when blocked (e.g. the EUR-Lex WAF challenge).
    """
    # Local already-downloaded file: read straight from disk.
    if source.local_path:
        logger.info("Reading %s from local file %s", source.document_id, source.local_path)
        content = Path(source.local_path).read_bytes()
        _validate_payload(source, content, status_code=200)
        return content

    # Remote download (EUR-Lex CELEX or direct URL).
    url = _EURLEX_URL.format(lang=source.language, celex=source.celex_id) if source.celex_id else source.url
    session = requests.Session()
    last_status = None
    for attempt in range(1, _DOWNLOAD_RETRIES + 1):
        logger.info("Downloading %s from %s (attempt %d/%d)", source.document_id, url, attempt, _DOWNLOAD_RETRIES)
        response = session.get(url, headers=_HTTP_HEADERS, timeout=60)
        response.raise_for_status()  # note: 202 is < 400, so handled below, not here
        last_status = response.status_code
        # A 202 means EUR-Lex is still generating / challenging; back off and retry.
        if response.status_code != 202 and response.content:
            _validate_payload(source, response.content, response.status_code)
            return response.content
        time.sleep(2.5)

    # Exhausted retries — validate once more to raise the most informative error.
    _validate_payload(source, response.content, last_status or 0)
    return response.content


# --- Step 2: upload to the Unity Catalog Volume ------------------------------
def upload_to_volume(workspace_client, file_name: str, content: bytes) -> str:
    """Upload raw bytes to the team5 Volume and return the absolute Volume path."""
    volume_path = f"{config.VOLUME_PATH}/{file_name}"
    logger.info("Uploading %s (%d bytes) -> %s", file_name, len(content), volume_path)
    workspace_client.files.upload(volume_path, BytesIO(content), overwrite=True)
    return volume_path


# --- Step 3: build + write Delta rows ----------------------------------------
def _bronze_schema():
    """Explicit Spark schema matching ``_BRONZE_DDL_COLUMNS`` (binary-safe)."""
    from pyspark.sql.types import (
        BinaryType,
        LongType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("document_id", StringType()),
            StructField("source_url", StringType()),
            StructField("source_authority", StringType()),
            StructField("celex_id", StringType()),
            StructField("file_name", StringType()),
            StructField("file_type", StringType()),
            StructField("language", StringType()),
            StructField("regulation_title", StringType()),
            StructField("regulation_category", StringType()),
            StructField("compliance_domain", StringType()),
            StructField("document_version", StringType()),
            StructField("volume_path", StringType()),
            StructField("raw_content", BinaryType()),
            StructField("content_size_bytes", LongType()),
            StructField("ingestion_timestamp", TimestampType()),
        ]
    )


def _build_row(source: RegulatorySource, content: bytes, volume_path: str) -> dict:
    """Shape one downloaded document into a Bronze table row."""
    source_url = (
        _EURLEX_URL.format(lang=source.language, celex=source.celex_id)
        if source.celex_id
        else source.url
    )
    return {
        "document_id": source.document_id,
        "source_url": source_url,
        "source_authority": source.authority,
        "celex_id": source.celex_id,
        "file_name": source.file_name,
        "file_type": source.file_type,
        "language": source.language,
        "regulation_title": source.title,
        "regulation_category": source.category,
        "compliance_domain": source.compliance_domain,
        "document_version": source.version,
        "volume_path": volume_path,
        "raw_content": bytearray(content),  # Spark BinaryType <- bytearray
        "content_size_bytes": len(content),
        "ingestion_timestamp": datetime.now(timezone.utc),
    }


def ensure_bronze_table(spark) -> None:
    """Create the Bronze Delta table if it does not exist (idempotent)."""
    spark.sql(
        f"CREATE TABLE IF NOT EXISTS {config.BRONZE_TABLE} ("
        f"{_BRONZE_DDL_COLUMNS}) USING DELTA "
        f"COMMENT 'Team5 medallion BRONZE: raw EU regulatory documents as ingested'"
    )


def write_bronze(spark, rows: list[dict]) -> int:
    """MERGE the given rows into the Bronze table keyed on ``document_id``.

    Returns the number of rows written. Using MERGE (not append) makes
    re-ingestion idempotent — a document already in Bronze is refreshed, not
    duplicated.
    """
    if not rows:
        logger.warning("write_bronze: no rows to write")
        return 0

    ensure_bronze_table(spark)

    source_df = spark.createDataFrame(rows, schema=_bronze_schema())
    source_df.createOrReplaceTempView("_bronze_updates")

    spark.sql(
        f"""
        MERGE INTO {config.BRONZE_TABLE} AS target
        USING _bronze_updates AS source
          ON target.document_id = source.document_id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
        """
    )
    return len(rows)


# --- Orchestrator ------------------------------------------------------------
def ingest_bronze(spark=None, sources: list[RegulatorySource] | None = None) -> int:
    """Run the full Bronze layer for the configured sources.

    download (local) -> upload to Volume -> MERGE into the Bronze Delta table.
    Returns the number of documents ingested. Individual download failures are
    logged and skipped so one bad source does not abort the whole run.
    """
    spark = spark or config.get_spark()
    sources = sources if sources is not None else get_default_sources()
    config.ensure_schema(spark)

    workspace_client = get_workspace_client()
    rows: list[dict] = []
    for source in sources:
        try:
            content = download_source(source)
            volume_path = upload_to_volume(workspace_client, source.file_name, content)
            rows.append(_build_row(source, content, volume_path))
        except Exception:  # noqa: BLE001 - keep going on a single bad source
            logger.exception("Bronze ingestion failed for %s; skipping", source.document_id)

    written = write_bronze(spark, rows)
    logger.info("Bronze layer complete: %d/%d documents written to %s", written, len(sources), config.BRONZE_TABLE)
    return written


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    ingest_bronze()
