"""
This file defines the RAGPipeline class, which encapsulates the entire
Retrieval-Augmented Generation (RAG) process. The pipeline includes methods
for ingesting documents, retrieving relevant chunks based on a user query,
building a context from the retrieved chunks, and generating an answer
using a language model.
"""

from src.team5Rag.processing.chunking import create_chunks
from src.team5Rag.ingestion.readers import DocumentLoader
from pathlib import Path


class RAGPipeline:
    def __init__(self, pdf_path, embedding_model, vector_store, llm, top_k: int, loader: DocumentLoader | None = None, ):
        self.pdf_path = pdf_path
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm = llm
        self.top_k = top_k
        self.loader = loader or DocumentLoader()

    def ingest(self, source_path: Path | None = None):
        """
        Full ingestion pipeline: chunk → embed → store
        """
        if source_path is None:
            source_path = self.pdf_path
            print(f'Path in: {source_path}')
            
        print(f'Path out: {source_path}')
        
        print("Reading Documents...")
        pages = self.loader.load(Path(source_path))
        print("Creating chunks...")
        chunks = create_chunks(pages)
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