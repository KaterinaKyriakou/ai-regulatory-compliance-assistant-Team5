"""
This module provides functionality to chunk text extracted from parsed documents.
"""

from hashlib import sha256
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import AzureOpenAIEmbeddings


# helper function to chunk text semantically
def chunk_text(text: str) -> list[str]:
    """
    Semantic chunking 
    """

    # Configure the embedding model that will be used to measure
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment="text-embedding-3-large",
    )

    # # "percentile" + 95 means: only cut where the semantic shift is
    # in the top 5% most dramatic — producing fewer, larger, coherent chunks.
    # Lower values (e.g. 80) produce more, smaller chunks.
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95, 
    )

    return splitter.split_text(text)


def create_chunks(pages: list[dict]) -> list[dict[str, str | int]]:
    chunk_rows = []

    for page in pages:
        page_number = page["page_number"]
        source_file = page["source_file"]
        text = page["text"]

        chunks = chunk_text(text)

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = sha256(
                f"{source_file}|{page_number}|{chunk_index}|{chunk}".encode("utf-8")
            ).hexdigest()

            chunk_rows.append(
                {
                    "chunk_id": chunk_id,
                    "source_file": source_file,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "content": chunk,
                }
            )

    return chunk_rows