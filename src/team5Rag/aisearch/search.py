"""
search.py  —  SEARCH SERVICE  (Azure AI Search retrieval)
=========================================================

Reusable retrieval over the ``team5`` Azure AI Search index. Exposes:

    createEmbedding(text)        -> 1536-dim query vector (Azure OpenAI)
    vector_search(query, k)      -> pure vector (semantic) search
    hybrid_search(query, k)      -> keyword + vector search (RRF fusion)

Both searches return a list of hit dicts carrying the chunk text, all index
metadata, a relevance score, and a ready-to-render ``citation`` block
(regulation title, article, source URL). The RAG chain and the API consume
these directly.

Credentials come exclusively from the environment / .env (see
``team5Rag.databricks.config``) — nothing is hardcoded here.
"""

from __future__ import annotations

import logging

from team5Rag.databricks import config
from team5Rag.databricks.azure_search import INDEX_SELECT_FIELDS

logger = logging.getLogger(__name__)

# How many candidates to pull for the vector leg of a search.
_DEFAULT_K = 5


# --- Query embedding ---------------------------------------------------------
def createEmbedding(text: str) -> list[float]:
    """Embed a query string into a 1536-dim vector with Azure OpenAI.

    Named to match the team's existing examples. Uses the *same* deployment and
    dimensions as the Gold document embeddings (config is the single source of
    truth), so query and document vectors live in the same space.
    """
    from openai import AzureOpenAI

    if not config.AZURE_OPENAI_API_KEY:
        raise RuntimeError("AZURE_OPENAI_API_KEY is not set — cannot embed the query.")

    client = AzureOpenAI(
        api_key=config.AZURE_OPENAI_API_KEY,
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_version=config.AZURE_OPENAI_API_VERSION,
    )
    response = client.embeddings.create(
        input=[text],
        model=config.EMBEDDING_DEPLOYMENT,
        dimensions=config.EMBEDDING_DIMENSIONS,
    )
    return response.data[0].embedding


# --- Search client -----------------------------------------------------------
def _search_client():
    """Build a SearchClient for the team5 index (lazy import, env-driven creds)."""
    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
    except ImportError as exc:  # pragma: no cover - optional dep
        raise RuntimeError(
            "azure-search-documents is not installed. Run `uv add azure-search-documents`."
        ) from exc

    if not config.AI_SEARCH_API_KEY:
        raise RuntimeError("AI_SEARCH_API_KEY is not set in the environment/.env.")

    return SearchClient(
        endpoint=config.AI_SEARCH_ENDPOINT,
        index_name=config.AI_SEARCH_INDEX,
        credential=AzureKeyCredential(config.AI_SEARCH_API_KEY),
    )


def _vectorized_query(vector: list[float], k: int):
    """Build a VectorizedQuery against the index's ``embedding`` field."""
    from azure.search.documents.models import VectorizedQuery

    return VectorizedQuery(vector=vector, k_nearest_neighbors=k, fields="embedding")


def _to_hit(row: dict) -> dict:
    """Shape one Azure result row into a hit with a ready-to-render citation."""
    return {
        "chunk_id": row.get("chunk_id"),
        "chunk_text": row.get("chunk_text"),
        "score": row.get("@search.score"),
        "regulation_title": row.get("regulation_title"),
        "issuing_authority": row.get("issuing_authority"),
        "publication_date": row.get("publication_date"),
        "compliance_domain": row.get("compliance_domain"),
        "section_reference": row.get("section_reference"),
        "source": row.get("source"),
        "citation": {
            "regulation_title": row.get("regulation_title"),
            "article": row.get("section_reference"),
            "source_url": row.get("source"),
            "issuing_authority": row.get("issuing_authority"),
            "publication_date": row.get("publication_date"),
        },
    }


# --- Public search functions -------------------------------------------------
def vector_search(query: str, k: int = _DEFAULT_K) -> list[dict]:
    """Pure vector (semantic) search: embed the query and find nearest chunks.

    No keyword matching — retrieval is entirely by embedding similarity.
    """
    vector = createEmbedding(query)
    results = _search_client().search(
        search_text=None,
        vector_queries=[_vectorized_query(vector, k)],
        select=list(INDEX_SELECT_FIELDS),
        top=k,
    )
    return [_to_hit(row) for row in results]


def hybrid_search(query: str, k: int = _DEFAULT_K) -> list[dict]:
    """Hybrid search: keyword (BM25) + vector, fused by Azure's RRF.

    Passing both ``search_text`` and ``vector_queries`` makes Azure AI Search
    run both legs and combine them with Reciprocal Rank Fusion — better recall
    than either alone, which is why the assignment requires it. This is the
    retrieval used by the RAG chain.
    """
    vector = createEmbedding(query)
    results = _search_client().search(
        search_text=query,
        vector_queries=[_vectorized_query(vector, k)],
        select=list(INDEX_SELECT_FIELDS),
        top=k,
    )
    return [_to_hit(row) for row in results]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "When must a personal data breach be notified?"
    print(f"\nHybrid search for: {q!r}\n")
    for i, hit in enumerate(hybrid_search(q, k=3), start=1):
        print(f"[{i}] score={hit['score']:.4f} {hit['regulation_title']} / {hit['section_reference']}")
        print(f"    {(hit['chunk_text'] or '')[:200]}...\n")
