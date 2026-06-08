"""
file: src/mainprogram.py


"""

from src.team5Rag.core.config import settings

from team5Rag.embeddings import AzureEmbeddingModel
from team5Rag.store import VectorStore
from team5Rag.llm import AzureOpenAIChatLLM
from team5Rag.rag import RAGPipeline


def main():
    embedding_model = AzureEmbeddingModel()

    vector_store = VectorStore(
        persist_path=settings.CHROMA_PATH,
        collection_name=settings.COLLECTION_NAME,
    )

    llm = AzureOpenAIChatLLM()

    rag = RAGPipeline(
        pdf_path=settings.PDF_PATH,
        embedding_model=embedding_model,
        vector_store=vector_store,
        llm=llm,
        top_k=settings.TOP_K,
    )

    #rag.ingest()

    question = "Summarize the main points of the document."

    result = rag.ask(question)

    print("\nQUESTION:")
    print(result["question"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for item in result["retrieved_chunks"]:
        print(
            f"Page {item['metadata']['page_number']} | "
            f"Chunk {item['metadata']['chunk_index']} | "
            f"Distance: {item['distance']}"
        )


if __name__ == "__main__":
    main()