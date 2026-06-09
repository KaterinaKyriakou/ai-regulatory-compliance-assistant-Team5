"""
This file defines the RAGPipeline class, which encapsulates the entire
Retrieval-Augmented Generation (RAG) process. The pipeline includes methods
for ingesting documents, retrieving relevant chunks based on a user query,
building a context from the retrieved chunks, and generating an answer
using a language model.
"""

from src.team5Rag.processing.chunking import SemanticChunkingPipeline, RecursiveChunkingPipeline
from src.team5Rag.ingestion.readers import DocumentLoader
from src.team5Rag.ingestion.downloaders import DownloadManager
from src.team5Rag.core.domain import MetadataHandler
from pathlib import Path


class RAGPipeline:
    def __init__(self, embedding_model, vector_store, llm, top_k: int, download: bool = False, loader: DocumentLoader | None = None, ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm = llm
        self.top_k = top_k
        self.loader = loader or DocumentLoader()
        self.download = download


    def ingest(self, source_path: Path = Path("docs")):
        """
        Full ingestion pipeline: chunk → embed → store
        """
        if self.download:
            print("Downloading documents...")
            download_manager = DownloadManager(output_dir=source_path)
            download_metadata = download_manager.load()
        else:
            download_metadata = None
        print("Reading Documents...")
        pages = self.loader.load(Path(source_path))
        print("Handling metadata...")
        metadata_handler = MetadataHandler(
            downloader_results=download_metadata,
            parser_results=pages
        )
        pages = metadata_handler.merge_metadata()
        print("Creating chunks...")
        chunking_pipeline = RecursiveChunkingPipeline(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = chunking_pipeline.create_chunks(pages)
        print(f"Created {len(chunks)} chunks.")

        print("Creating embeddings...")
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_model.embed_documents(texts)

        print("Saving to ChromaDB...")
        self.vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
        )
        print("Ingestion completed.")
        

    def retrieve(self, question: str) -> list[dict]:
        """
        Find the most relevant chunks for a given question
        """
        query_embedding = self.embedding_model.embed_query(question)

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.top_k,
        )
        return results
    

    def build_context(self, retrieved_chunks: list[dict]) -> str:
        """
        Format retrieved chunks into a readable context block for the LLM.
        """
        context_blocks = []
        for item in retrieved_chunks:
            metadata = item["metadata"]
            context_blocks.append(
                f"Source: {metadata.get('source_file')}\n"
                f"Title: {metadata.get('regulation_title')}\n"
                f"Authority: {metadata.get('issuing_authority')}\n"
                f"Publication Date: {metadata.get('publication_date')}\n"
                f"Page: {metadata.get('page_number')}\n"
                f"Chunk: {metadata.get('chunk_index')}\n"
                f"Format: {metadata.get('pdf_format')}\n"
                f"Created: {metadata.get('creation_date')}\n"
                f"Modified: {metadata.get('modified_date')}\n"
                f"{item['content']}"
            )
        return "\n---\n".join(context_blocks)
    

    def ask(self, question: str) -> dict:
        """
        Full RAG pipeline: retrieve → build context → generate answer.
        """
        retrieved = self.retrieve(question)
        context = self.build_context(retrieved)
        answer = self.llm.generate(
            question=question,
            context=context,
        )

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": retrieved,
        }


# --- Module-level convenience API --------------------------------------------
# The API layer imports `answer_question` from here
# (`from ...rag.rag_pipeline import answer_question`). A single RAGPipeline is
# built lazily and reused, sharing the same VectorStore as storage.store.
BACKEND = "azure-openai"
_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    """Return a process-wide RAGPipeline, created on first use."""
    global _pipeline
    if _pipeline is None:
        # Imported lazily so importing this module doesn't build Azure clients.
        from src.team5Rag.embeddings.embeddings import AzureEmbeddingModel
        from src.team5Rag.llm.llm import AzureOpenAIChatLLM
        from src.team5Rag.storage.store import get_vector_store

        _pipeline = RAGPipeline(
            embedding_model=AzureEmbeddingModel(),
            vector_store=get_vector_store(),
            llm=AzureOpenAIChatLLM(),
            top_k=4,
        )
    return _pipeline


def answer_question(question: str, top_k: int | None = None) -> dict:
    """Run the full RAG pipeline for one question and return a grounded answer.

    Retrieves the most relevant chunks, asks the LLM to answer using only that
    context, and attaches citations for the web UI. Returns
    {question, answer, retrieved_chunks, backend, citations}.
    """
    pipeline = get_pipeline()
    if top_k:
        pipeline.top_k = top_k

    result = pipeline.ask(question)  # {question, answer, retrieved_chunks}
    result["backend"] = BACKEND
    result["citations"] = _build_citations(result.get("retrieved_chunks", []))
    return result


def _build_citations(chunks: list[dict]) -> list[dict]:
    """Shape retrieved chunks into the {title, source_file, snippet} the UI shows."""
    citations = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        snippet = (chunk.get("content") or "")[:240]
        citations.append(
            {
                "title": metadata.get("regulation_title")
                or metadata.get("source_file")
                or "Source",
                "source_file": metadata.get("source_file"),
                "snippet": snippet,
            }
        )
    return citations