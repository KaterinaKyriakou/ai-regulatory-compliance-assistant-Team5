"""
azure_search.py  —  GOLD -> AZURE AI SEARCH  (Step 4 indexing hook)
==================================================================

Pushes the Gold table (``...team5.gold_embedded_chunks``) into the Azure AI
Search index **team5-regulatory-index** for vector / hybrid retrieval.

The index schema is designed to receive a Gold row *directly*:

    Gold column          ->  index field
    --------------------     ------------------------------------------
    chunk_id             ->  chunk_id            (key)
    content              ->  chunk_text          (full-text searchable)
    embedding            ->  embedding           (1536-dim vector, HNSW)
    <metadata columns>   ->  filterable / facetable fields

Field names ``chunk_text`` + ``embedding`` match the team's existing query
examples (examples/ex3.py, search_with_embendings.py) so retrieval code already
written against those names works unchanged against this index.

This is the *hook*: the full retrieval service can come later. ``azure-search-
documents`` is imported lazily so the rest of the medallion package (and the
local dry-run) works even when that package is not installed.
"""

from __future__ import annotations

import logging

from team5Rag.databricks import config

logger = logging.getLogger(__name__)

# Upload batch size — well under the Azure AI Search 1000-docs / 16 MB limit.
_UPLOAD_BATCH_SIZE = 500


def _require_azure_search():
    """Import azure-search-documents, with an actionable error if it is missing."""
    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient
        from azure.search.documents.indexes.models import (
            HnswAlgorithmConfiguration,
            SearchableField,
            SearchField,
            SearchFieldDataType,
            SearchIndex,
            SimpleField,
            VectorSearch,
            VectorSearchProfile,
        )
    except ImportError as exc:  # pragma: no cover - depends on optional dep
        raise RuntimeError(
            "azure-search-documents is not installed. Run `uv add azure-search-documents` "
            "to enable pushing the Gold table into Azure AI Search."
        ) from exc

    return {
        "AzureKeyCredential": AzureKeyCredential,
        "SearchClient": SearchClient,
        "SearchIndexClient": SearchIndexClient,
        "HnswAlgorithmConfiguration": HnswAlgorithmConfiguration,
        "SearchableField": SearchableField,
        "SearchField": SearchField,
        "SearchFieldDataType": SearchFieldDataType,
        "SearchIndex": SearchIndex,
        "SimpleField": SimpleField,
        "VectorSearch": VectorSearch,
        "VectorSearchProfile": VectorSearchProfile,
    }


def build_index_definition():
    """Build the ``team5-regulatory-index`` definition (vector + rich metadata).

    Mirrors examples/exa2.py (1536-dim HNSW vector field) but adds the
    regulatory metadata fields as filterable/facetable so the retrieval layer
    can do hybrid search with filters (e.g. authority = 'EUR-Lex', domain =
    'Data Protection').
    """
    az = _require_azure_search()
    String = az["SearchFieldDataType"].String
    Single = az["SearchFieldDataType"].Single
    Int32 = az["SearchFieldDataType"].Int32
    Collection = az["SearchFieldDataType"].Collection

    vector_search = az["VectorSearch"](
        algorithms=[az["HnswAlgorithmConfiguration"](name="hnsw-config")],
        profiles=[az["VectorSearchProfile"](name="vector-profile", algorithm_configuration_name="hnsw-config")],
    )

    fields = [
        az["SimpleField"](name="chunk_id", type=String, key=True),
        az["SearchableField"](name="chunk_text", type=String),
        az["SearchField"](
            name="embedding",
            type=Collection(Single),
            searchable=True,
            vector_search_dimensions=config.EMBEDDING_DIMENSIONS,
            vector_search_profile_name="vector-profile",
        ),
        # --- regulatory metadata (filterable / facetable for hybrid search) ---
        az["SearchableField"](name="regulation_title", type=String, filterable=True),
        az["SimpleField"](name="document_id", type=String, filterable=True, facetable=True),
        az["SimpleField"](name="issuing_authority", type=String, filterable=True, facetable=True),
        az["SimpleField"](name="regulation_category", type=String, filterable=True, facetable=True),
        az["SimpleField"](name="compliance_domain", type=String, filterable=True, facetable=True),
        az["SimpleField"](name="publication_date", type=String, filterable=True, sortable=True),
        az["SimpleField"](name="document_version", type=String, filterable=True),
        az["SimpleField"](name="source_url", type=String, filterable=True),
        az["SimpleField"](name="source_file", type=String, filterable=True),
        az["SimpleField"](name="celex_id", type=String, filterable=True),
        az["SimpleField"](name="language", type=String, filterable=True, facetable=True),
        az["SimpleField"](name="section_reference", type=String, filterable=True),
        az["SearchField"](
            name="article_references",
            type=Collection(String),
            filterable=True,
            facetable=True,
        ),
        az["SimpleField"](name="page_number", type=Int32, filterable=True, sortable=True),
        az["SimpleField"](name="char_count", type=Int32, sortable=True),
    ]

    return az["SearchIndex"](name=config.AI_SEARCH_INDEX, fields=fields, vector_search=vector_search)


def create_index() -> None:
    """Create (or update) the team5-regulatory-index in Azure AI Search."""
    az = _require_azure_search()
    if not config.AI_SEARCH_API_KEY:
        raise RuntimeError("AI_SEARCH_API_KEY (or AI_API_KEY) is not set — cannot create the index.")

    index_client = az["SearchIndexClient"](
        endpoint=config.AI_SEARCH_ENDPOINT,
        credential=az["AzureKeyCredential"](config.AI_SEARCH_API_KEY),
    )
    index_client.create_or_update_index(build_index_definition())
    logger.info("Azure AI Search index %r is ready at %s", config.AI_SEARCH_INDEX, config.AI_SEARCH_ENDPOINT)


def _gold_row_to_document(row: dict) -> dict:
    """Map one Gold row to an Azure AI Search document (content -> chunk_text)."""
    return {
        "chunk_id": row["chunk_id"],
        "chunk_text": row.get("content"),
        "embedding": [float(x) for x in (row.get("embedding") or [])],
        "regulation_title": row.get("regulation_title"),
        "document_id": row.get("document_id"),
        "issuing_authority": row.get("issuing_authority"),
        "regulation_category": row.get("regulation_category"),
        "compliance_domain": row.get("compliance_domain"),
        "publication_date": row.get("publication_date"),
        "document_version": row.get("document_version"),
        "source_url": row.get("source_url"),
        "source_file": row.get("source_file"),
        "celex_id": row.get("celex_id"),
        "language": row.get("language"),
        "section_reference": row.get("section_reference"),
        "article_references": list(row.get("article_references") or []),
        "page_number": row.get("page_number"),
        "char_count": row.get("char_count"),
    }


def push_gold_to_index(spark=None, create: bool = True) -> int:
    """Read the Gold table and upload every row to the Azure AI Search index.

    Set ``create=False`` to skip (re)creating the index. Returns the number of
    documents uploaded. Uploads in batches to respect the service limits.
    """
    az = _require_azure_search()
    spark = spark or config.get_spark()

    if create:
        create_index()

    search_client = az["SearchClient"](
        endpoint=config.AI_SEARCH_ENDPOINT,
        index_name=config.AI_SEARCH_INDEX,
        credential=az["AzureKeyCredential"](config.AI_SEARCH_API_KEY),
    )

    gold_rows = [r.asDict() for r in spark.read.table(config.GOLD_TABLE).collect()]
    documents = [_gold_row_to_document(r) for r in gold_rows]

    uploaded = 0
    for start in range(0, len(documents), _UPLOAD_BATCH_SIZE):
        batch = documents[start : start + _UPLOAD_BATCH_SIZE]
        search_client.upload_documents(documents=batch)
        uploaded += len(batch)

    logger.info("Pushed %d documents from %s -> index %r", uploaded, config.GOLD_TABLE, config.AI_SEARCH_INDEX)
    return uploaded


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    push_gold_to_index()
