"""
This module provides functionality to chunk text extracted from parsed documents.
"""

from hashlib import sha256
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import AzureOpenAIEmbeddings
from src.team5Rag.core.config import settings


def get_embedding_model():
    """
    Return configured LangChain Azure OpenAI Embeddings
    """
    return AzureOpenAIEmbeddings(
        azure_deployment=settings.EMBEDDING_MODEL_NAME,
        openai_api_version=settings.AZURE_OPENAI_API_VERSION,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        openai_api_key=settings.AZURE_OPENAI_API_KEY,
    )

# helper function to chunk text semantically
def chunk_text(text: str) -> list[str]:
    """
    Semantic chunking 
    """

    embeddings = get_embedding_model()

    # # "percentile" + 95 means: only cut where the semantic shift is
    # in the top 5% most dramatic — producing fewer, larger, coherent chunks.
    # Lower values (e.g. 80) produce more, smaller chunks.
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=70, 
    )

    return splitter.split_text(text)


def create_chunks(pages: list[dict]) -> list[dict[str, str | int]]:
    """
    Create chunks with metadata
    """
    chunk_rows = []
    
    print(f"Loaded {len(pages)} pages from PDF")
    print("First page sample:", pages[0] if pages else "No pages!")

    for page in pages:
        text = page.get("text")

        # Skip empty pages
        if not text:   
            continue

        metadata = page.get("metadata", {})
        source_meta = metadata.get("source", {})
        document_meta = metadata.get("document", {})
        pipeline_meta = metadata.get("pipeline", {})
        source_file = source_meta.get("source_file")
        page_number = pipeline_meta.get("page_number")

        chunks = chunk_text(text)

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = sha256(
                f"{source_file}|{page_number}|{chunk_index}|{chunk[:100]}".encode("utf-8")
            ).hexdigest()

            chunk_rows.append({
                "chunk_id": chunk_id,
                "content": chunk,
                "chunk_index": chunk_index,
                "source_file": source_file,
                "regulation_title": document_meta.get("title"),
                "issuing_authority": document_meta.get("issuing_authority"),
                "publication_date": document_meta.get("publication_date"),
                "page_number": page_number,
                "pdf_format": pipeline_meta.get("pdf_format"),
                "creation_date": pipeline_meta.get("creation_date"),
                "modified_date": pipeline_meta.get("modified_date"),
            })

    return chunk_rows