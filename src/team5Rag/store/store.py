"""
store.py  —  VECTOR STORE LAYER  (ChromaDB)
===========================================
A thin wrapper around a local ChromaDB collection.

We store the chunk text together with embeddings we computed ourselves
(Azure, via embeddings.py), so Chroma is used purely as a similarity index —
the single embedding path stays in the pipeline, not hidden inside Chroma.

This class implements exactly the interface RAGPipeline already calls:
    add_chunks(chunks, embeddings)  ->  upsert chunks + their vectors
    search(query_embedding, top_k)  ->  list[dict] (content / metadata / ...)

Later in Databricks, replace this class with Databricks Vector Search.
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings


# Local on-disk location for the Chroma index (repo_root/chroma_db).
# store.py lives at src/team5Rag/storage/store.py -> parents[3] is the repo root.
CHROMA_DIR = Path(__file__).resolve().parents[3] / "chroma_db"
COLLECTION_NAME = "team5_regulations"

# Chroma metadata values must be primitives (str / int / float / bool).
# These are the chunk fields RAGPipeline.build_context() reads back. Anything
# that is None or not a primitive (e.g. a datetime) is dropped or stringified.
_METADATA_FIELDS = (
    "chunk_index",
    "source_file",
    "regulation_title",
    "issuing_authority",
    "publication_date",
    "page_number",
    "pdf_format",
    "creation_date",
    "modified_date",
)


class VectorStore:
    """
    Local Chroma vector database.
    """

    def __init__(
        self,
        persist_path: Path | str = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ):
        self.client = chromadb.PersistentClient(
            path=str(persist_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        """Upsert chunks and their precomputed embeddings into the collection."""
        if not chunks:
            return

        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["content"] for chunk in chunks]
        metadatas = [self._clean_metadata(chunk) for chunk in chunks]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
#SimilaritySearch
    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        """Return the `top_k` chunks most similar to the query embedding."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        # Chroma nests results one list per query. An empty store returns
        # empty lists, so guard against that to avoid IndexError.
        ids = results["ids"][0] if results.get("ids") else []
        documents = results["documents"][0] if results.get("documents") else []
        metadatas = results["metadatas"][0] if results.get("metadatas") else []
        distances = results["distances"][0] if results.get("distances") else []

        retrieved = []
        for i in range(len(ids)):
            retrieved.append(
                {
                    "chunk_id": ids[i],
                    "content": documents[i],
                    "metadata": metadatas[i],
                    "distance": distances[i],
                }
            )
        return retrieved

    def count(self) -> int:
        """Number of chunks currently stored (handy for sanity checks)."""
        return self.collection.count()

    @staticmethod
    def _clean_metadata(chunk: dict) -> dict:
        """Keep only Chroma-safe metadata values (drop None, stringify the rest)."""
        clean: dict = {}
        for field in _METADATA_FIELDS:
            value = chunk.get(field)
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                clean[field] = value
            else:
                clean[field] = str(value)
        return clean


# --- Module-level convenience API --------------------------------------------
# The API layer imports `search` from here (`from ...storage.store import search`).
# A single VectorStore (and query embedder) is built lazily and reused.
_store: VectorStore | None = None
_query_embedder = None


def get_vector_store() -> VectorStore:
    """Return a process-wide VectorStore, created on first use."""
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def search(query: str, top_k: int = 4) -> list[dict]:
    """Return the `top_k` chunks most relevant to a query string.

    Embeds the query with the Azure model, then runs a similarity search
    against the store. Returns a list of {chunk_id, content, metadata, distance}.
    """
    global _query_embedder
    if _query_embedder is None:
        # Imported lazily so importing this module doesn't require Azure config.
        from src.team5Rag.embeddings.embeddings import AzureEmbeddingModel

        _query_embedder = AzureEmbeddingModel()

    query_embedding = _query_embedder.embed_query(query)
    return get_vector_store().search(query_embedding=query_embedding, top_k=top_k)
