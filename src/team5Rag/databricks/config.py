"""
config.py  —  MEDALLION PIPELINE CONFIGURATION  (single source of truth)
========================================================================

Every Unity Catalog name, Azure coordinate and tuning knob used by the
Bronze / Silver / Gold layers lives here so the rest of the package never
hard-codes a string.  All values are read from the environment first (so the
same code runs unchanged locally via ``databricks-connect`` and as a deployed
Databricks job), falling back to the **team5** coordinates discovered in the
reference ``examples/`` folder.

Namespace decision (Team 5)
---------------------------
The brief wrote tables as ``team5.bronze.regulatory_documents``.  In this
workspace the team does *not* own a metastore catalog called ``team5`` — it
owns the schema ``accenture2026dbcks.team5``.  So we keep the single existing
schema and encode the medallion layer as a **table-name prefix**:

    accenture2026dbcks.team5.bronze_regulatory_documents
    accenture2026dbcks.team5.silver_document_chunks
    accenture2026dbcks.team5.gold_embedded_chunks

This honours "everything is team5-scoped" while needing zero new catalogs or
elevated permissions.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Repo root (config.py lives at src/team5Rag/databricks/config.py -> parents[3]).
REPO_ROOT = Path(__file__).resolve().parents[3]

# Load a local .env when present (no-op on a Databricks cluster, where the
# values come from the job environment / secret scope instead).
load_dotenv()


def _env(name: str, default: str) -> str:
    """Read an environment variable, falling back to ``default`` when unset/blank."""
    value = os.getenv(name)
    return value if value else default


# --- Unity Catalog namespace -------------------------------------------------
# Catalog + schema the team already owns. The medallion layer is encoded as a
# table prefix (see module docstring) rather than a separate schema/catalog.
CATALOG: str = _env("TEAM5_CATALOG", "accenture2026dbcks")
SCHEMA: str = _env("TEAM5_SCHEMA", "team5")

# Layer table *names* (prefix encodes Bronze/Silver/Gold).
BRONZE_TABLE_NAME: str = "bronze_regulatory_documents"
SILVER_TABLE_NAME: str = "silver_document_chunks"
GOLD_TABLE_NAME: str = "gold_embedded_chunks"


def _fqn(table_name: str) -> str:
    """Return the fully-qualified ``catalog.schema.table`` name."""
    return f"{CATALOG}.{SCHEMA}.{table_name}"


# Fully-qualified table names — import these everywhere instead of building strings.
BRONZE_TABLE: str = _fqn(BRONZE_TABLE_NAME)
SILVER_TABLE: str = _fqn(SILVER_TABLE_NAME)
GOLD_TABLE: str = _fqn(GOLD_TABLE_NAME)

# --- Unity Catalog Volume (raw file landing zone) ----------------------------
# Raw downloaded documents are uploaded here before being registered in Bronze.
# NB: the existing team5 volume is literally named "volume" (verified via
# SHOW VOLUMES) — not "data" as an early example assumed. The team lacks
# CREATE VOLUME on the schema, so we target the volume that already exists.
VOLUME_NAME: str = _env("TEAM5_VOLUME", "volume")
VOLUME_PATH: str = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME_NAME}"

# --- Local ingestion drop-folder ---------------------------------------------
# Default local folder the pipeline ingests from when no source directory is
# given (the API's POST /ingest and the run_pipeline CLI both default to it).
# Drop your already-downloaded regulatory PDFs/DOCX/HTML here, then ingest.
INGEST_DIR: str = _env("TEAM5_INGEST_DIR", str(REPO_ROOT / "data" / "ingest"))

# --- databricks-connect ------------------------------------------------------
# Local ~/.databrickscfg *auth profile* used for local dry-runs only. This is a
# CLI credential profile name (infrastructure), NOT a Unity Catalog
# catalog/schema/index — the team5 namespace is defined entirely above. The
# default "train16" is this workspace's existing profile (its host matches the
# bundle's workspace host); override with the DATABRICKS_CONFIG_PROFILE env var
# if yours differs. On a real cluster the global ``spark`` exists and this is
# ignored (see get_spark()).
DATABRICKS_PROFILE: str = _env("DATABRICKS_CONFIG_PROFILE", "train16")
USE_SERVERLESS: bool = _env("TEAM5_SERVERLESS", "true").lower() == "true"

# --- Azure OpenAI embeddings -------------------------------------------------
# NB: the project's core/config.py defaults the embedding deployment to
# "gpt-4.1" (a *chat* model). The Azure AI Search index is hard-wired to 1536
# dimensions, which is text-embedding-3-small — so we pin that here and read
# only the shared credentials from the environment.
AZURE_OPENAI_ENDPOINT: str = _env("AZURE_OPENAI_ENDPOINT", "https://accenture2026ab.openai.azure.com/")
AZURE_OPENAI_API_KEY: str = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION: str = _env("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
EMBEDDING_DEPLOYMENT: str = _env("TEAM5_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
EMBEDDING_DIMENSIONS: int = int(_env("TEAM5_EMBEDDING_DIMENSIONS", "1536"))

# --- Azure AI Search (Gold -> index + retrieval) -----------------------------
AI_SEARCH_ENDPOINT: str = _env("AI_SEARCH_ENDPOINT", "https://accenture2026search.search.windows.net")
# Admin key — read ONLY from a dedicated var. NB: do not fall back to AI_API_KEY:
# in this project's .env that is the Groq/LLM-proxy key, not the Search key.
# Keep the real value in .env (gitignored), never hardcoded in source.
AI_SEARCH_API_KEY: str = os.getenv("AI_SEARCH_API_KEY", "")
AI_SEARCH_INDEX: str = _env("TEAM5_SEARCH_INDEX", "team5")

# --- Chunking knobs ----------------------------------------------------------
# Recursive character splitting parameters for the Silver layer. Regulatory
# text is dense, so 1000/200 (the examples' values) gives self-contained chunks
# with enough overlap to keep article references intact across boundaries.
CHUNK_SIZE: int = int(_env("TEAM5_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(_env("TEAM5_CHUNK_OVERLAP", "200"))

# --- Chunking strategy toggle (recursive vs semantic) ------------------------
# A simple True/False switch. False (default) = RECURSIVE character splitting
# (fast, deterministic, no API calls). True = SEMANTIC chunking (embedding-driven
# breakpoints — more topically-coherent chunks, but it calls the Azure embedding
# API *while chunking*, including on Spark executors in distributed mode, which
# then need the Azure credentials). Flip it with TEAM5_SEMANTIC_CHUNKING=true.
SEMANTIC_CHUNKING: bool = _env("TEAM5_SEMANTIC_CHUNKING", "false").lower() == "true"
# Knobs used ONLY when SEMANTIC_CHUNKING is True:
#  - breakpoint percentile: cut where the semantic shift is in the top
#    (100 - amount)% — higher = fewer, larger, more coherent chunks.
#  - max chars: SemanticChunker has no max size, so a long uniform article could
#    become one huge chunk that exceeds the embedding token limit at Gold; any
#    chunk over this is re-split with the recursive splitter. ~6000 chars ≈ 1500
#    tokens, well under text-embedding-3-small's 8191-token limit.
SEMANTIC_BREAKPOINT_PERCENTILE: int = int(_env("TEAM5_SEMANTIC_BREAKPOINT_PERCENTILE", "95"))
SEMANTIC_MAX_CHARS: int = int(_env("TEAM5_SEMANTIC_MAX_CHARS", "6000"))


@dataclass(frozen=True)
class MedallionConfig:
    """Immutable snapshot of the pipeline configuration (handy for logging/tests)."""

    catalog: str = CATALOG
    schema: str = SCHEMA
    bronze_table: str = BRONZE_TABLE
    silver_table: str = SILVER_TABLE
    gold_table: str = GOLD_TABLE
    volume_path: str = VOLUME_PATH
    embedding_deployment: str = EMBEDDING_DEPLOYMENT
    embedding_dimensions: int = EMBEDDING_DIMENSIONS
    ai_search_index: str = AI_SEARCH_INDEX
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    _tables: tuple[str, ...] = field(default=(BRONZE_TABLE, SILVER_TABLE, GOLD_TABLE), repr=False)


CONFIG = MedallionConfig()


def get_spark(profile: str | None = None):
    """Return a SparkSession that works both on Databricks and locally.

    On a Databricks cluster/notebook the global ``spark`` already exists and is
    returned as-is. Locally we build a :class:`DatabricksSession` — preferring an
    explicit ``DATABRICKS_HOST`` + ``DATABRICKS_TOKEN`` (headless, works on a
    server/CI/container with no browser) and otherwise falling back to the cached
    ``~/.databrickscfg`` OAuth profile (the ``Author + dry-run locally`` flow).
    """
    # 1) Databricks runtime: a global `spark` is injected into the namespace.
    try:  # pragma: no cover - only true inside Databricks
        return spark  # type: ignore[name-defined]  # noqa: F821
    except NameError:
        pass

    # 2) Local: build a databricks-connect session.
    from databricks.connect import DatabricksSession

    # Prefer explicit host+token from the environment (the SDK reads
    # DATABRICKS_HOST / DATABRICKS_TOKEN directly — no browser needed); otherwise
    # use the cached ~/.databrickscfg OAuth profile.
    if os.getenv("DATABRICKS_HOST") and os.getenv("DATABRICKS_TOKEN"):
        builder = DatabricksSession.builder
    else:
        builder = DatabricksSession.builder.profile(profile or DATABRICKS_PROFILE)
    if USE_SERVERLESS:
        builder = builder.serverless(True)
    return builder.getOrCreate()


def ensure_schema(spark) -> None:
    """Best-effort ensure the schema + volume exist (idempotent, never fatal).

    The **catalog is assumed to already exist** — Team 5 owns the schema
    ``accenture2026dbcks.team5`` but not the metastore, so ``CREATE CATALOG``
    would raise ``PERMISSION_DENIED``. Schema/volume creation is wrapped: in
    this workspace both already exist (the ``IF NOT EXISTS`` makes it a no-op),
    and on a fresh workspace where the team *does* have rights it creates them.
    A permission error here is logged, not raised, because the objects already
    being present is the normal, healthy case.
    """
    for statement, what in (
        (f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}", "schema"),
        (f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME_NAME}", "volume"),
    ):
        try:
            spark.sql(statement)
        except Exception as exc:  # noqa: BLE001 - already-exists / no-privilege is fine
            logger.warning(
                "ensure_schema: could not ensure %s via %r (%s) — assuming it already exists",
                what,
                statement,
                type(exc).__name__,
            )
