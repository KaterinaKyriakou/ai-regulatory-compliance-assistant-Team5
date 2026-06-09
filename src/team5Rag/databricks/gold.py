"""
gold.py  —  GOLD LAYER  (embedded, AI-ready)
============================================

Gold takes the Silver chunks and attaches an embedding vector, producing the
final AI-ready table ``...team5.gold_embedded_chunks``. This table is the
direct feed for **Azure AI Search** (index ``team5-regulatory-index``): every
column maps to an index field, and the ``embedding`` column matches the index's
1536-dim vector field exactly.

Embeddings are generated with Azure OpenAI ``text-embedding-3-small`` (1536
dims). The work runs **distributed** through Spark's ``mapInPandas`` (batched
API calls per partition) — PySpark, not a local pandas pipeline. A driver-side
mode is available for local dry-runs.

Production note: on Databricks you can swap :func:`embed_texts` for the native
``ai_query('databricks-gte-large-en', content)`` Foundation Model endpoint to
avoid per-row external API calls (mirrors the hint in embeddings.py).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from team5Rag.databricks import config

logger = logging.getLogger(__name__)

# Batch size for Azure embedding calls — keeps each request well under token limits.
_EMBED_BATCH_SIZE = 64


# =============================================================================
# Embedding core (Azure OpenAI)
# =============================================================================
def _azure_client():
    """Build an Azure OpenAI client from the pinned team5 embedding config."""
    from openai import AzureOpenAI

    if not config.AZURE_OPENAI_API_KEY:
        raise RuntimeError(
            "AZURE_OPENAI_API_KEY is not set — add it to .env (local) or the cluster "
            "secret scope (Databricks) before running the Gold layer."
        )
    return AzureOpenAI(
        api_key=config.AZURE_OPENAI_API_KEY,
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_version=config.AZURE_OPENAI_API_VERSION,
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts with Azure OpenAI, batching to respect API limits.

    Returns one 1536-dim vector per input text, in the same order.
    """
    if not texts:
        return []

    client = _azure_client()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), _EMBED_BATCH_SIZE):
        batch = texts[start : start + _EMBED_BATCH_SIZE]
        # Pin `dimensions` so the produced vector length ALWAYS matches both the
        # value written into the Gold `embedding_dimensions` column and the Azure
        # AI Search index's vector field. config is the single source of truth —
        # without this, overriding TEAM5_EMBEDDING_DIMENSIONS/DEPLOYMENT would
        # silently desync vectors from the index and the feed would be rejected.
        # (text-embedding-3-small/-large support the `dimensions` parameter.)
        response = client.embeddings.create(
            input=batch,
            model=config.EMBEDDING_DEPLOYMENT,
            dimensions=config.EMBEDDING_DIMENSIONS,
        )
        # API guarantees response.data is ordered to match the input batch.
        vectors.extend([item.embedding for item in response.data])

    # Fail fast (here, not at the Azure AI Search upload) on any dimension drift.
    if vectors and len(vectors[0]) != config.EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Embedding length {len(vectors[0])} != configured EMBEDDING_DIMENSIONS "
            f"{config.EMBEDDING_DIMENSIONS} — check TEAM5_EMBEDDING_DEPLOYMENT/DIMENSIONS."
        )
    return vectors


# =============================================================================
# Spark schema + wiring
# =============================================================================
def gold_schema():
    """Silver schema + embedding columns (the Azure AI Search feed contract)."""
    from pyspark.sql.types import (
        ArrayType,
        FloatType,
        IntegerType,
        StringType,
        StructField,
        TimestampType,
    )

    from team5Rag.databricks.silver import silver_schema

    fields = list(silver_schema().fields)
    fields += [
        StructField("embedding", ArrayType(FloatType())),
        StructField("embedding_model", StringType()),
        StructField("embedding_dimensions", IntegerType()),
        StructField("embedded_timestamp", TimestampType()),
    ]
    from pyspark.sql.types import StructType

    return StructType(fields)


def _embed_partition(pdf_iter):
    """mapInPandas function: embed a partition of Silver chunks.

    Receives an iterator of pandas DataFrames (Silver rows) and yields the same
    rows plus the embedding columns. Batches the Azure calls per input frame.
    """
    import pandas as pd

    model = config.EMBEDDING_DEPLOYMENT
    dims = config.EMBEDDING_DIMENSIONS
    stamp = datetime.now(timezone.utc)
    out_columns = [f.name for f in gold_schema().fields]

    for batch in pdf_iter:
        if batch.empty:
            yield pd.DataFrame(columns=out_columns)
            continue
        texts = batch["content"].fillna("").astype(str).tolist()
        batch = batch.copy()
        batch["embedding"] = embed_texts(texts)
        batch["embedding_model"] = model
        batch["embedding_dimensions"] = dims
        batch["embedded_timestamp"] = stamp
        yield batch[out_columns]


def ensure_gold_table(spark) -> None:
    """Create the Gold Delta table from the schema if it does not exist."""
    (
        spark.createDataFrame([], schema=gold_schema())
        .write.format("delta")
        .mode("ignore")
        .saveAsTable(config.GOLD_TABLE)
    )
    spark.sql(
        f"COMMENT ON TABLE {config.GOLD_TABLE} IS "
        f"'Team5 medallion GOLD: embedded, AI-ready chunks (feeds Azure AI Search team5-regulatory-index)'"
    )


def build_gold(spark=None, distributed: bool = True) -> int:
    """Read Silver, attach embeddings, write the Gold table.

    Parameters
    ----------
    distributed:
        ``True`` (default) embeds on executors via ``mapInPandas`` (the cluster
        needs the Azure credentials in its environment/secret scope).
        ``False`` embeds on the driver — used by the local dry-run where the
        driver has the .env credentials.

    Returns the number of rows in the Gold table after the write.
    """
    spark = spark or config.get_spark()
    silver_df = spark.read.table(config.SILVER_TABLE)

    if distributed:
        gold_df = silver_df.mapInPandas(_embed_partition, schema=gold_schema())
    else:
        rows = [r.asDict() for r in silver_df.collect()]
        vectors = embed_texts([r["content"] or "" for r in rows])
        stamp = datetime.now(timezone.utc)
        for row, vector in zip(rows, vectors):
            row["embedding"] = [float(x) for x in vector]
            row["embedding_model"] = config.EMBEDDING_DEPLOYMENT
            row["embedding_dimensions"] = config.EMBEDDING_DIMENSIONS
            row["embedded_timestamp"] = stamp
        gold_df = spark.createDataFrame(rows, schema=gold_schema())

    ensure_gold_table(spark)
    gold_df.createOrReplaceTempView("_gold_updates")
    spark.sql(
        f"""
        MERGE INTO {config.GOLD_TABLE} AS target
        USING _gold_updates AS source
          ON target.chunk_id = source.chunk_id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
        """
    )

    written = spark.read.table(config.GOLD_TABLE).count()
    logger.info("Gold layer complete: %s now holds %d embedded chunks", config.GOLD_TABLE, written)
    return written


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    build_gold()
