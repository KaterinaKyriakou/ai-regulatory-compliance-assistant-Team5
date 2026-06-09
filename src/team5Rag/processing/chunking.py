from hashlib import sha256
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
# from langchain_ollama import OllamaEmbeddings
from src.team5Rag.core.config import settings
import re


class SemanticChunkingPipeline:
    """
    Pipeline for semantic chunking of parsed document pages.
    """

    def __init__(self, settings):
        self.settings = settings
        self.embeddings = self._get_embedding_model()

    def _get_embedding_model(self):
        """
        Return configured LangChain Azure OpenAI Embeddings.
        """
        return AzureOpenAIEmbeddings(
            azure_deployment=self.settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            openai_api_version=self.settings.AZURE_OPENAI_API_VERSION,
            azure_endpoint=self.settings.AZURE_OPENAI_ENDPOINT,
            openai_api_key=self.settings.AZURE_OPENAI_API_KEY,
        )

    # def _get_embedding_model(self):
    #     return OllamaEmbeddings(
    #     model="nomic-embed-text",
    #     base_url="http://localhost:11434",
    # )

    def chunk_text(self, text: str) -> list[str]:
        """
        Semantically split text into chunks.
        """
        splitter = SemanticChunker(
            embeddings=self.embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=95,
        )

        return splitter.split_text(text)

    def create_chunks(self, pages: list[dict]) -> list[dict[str, str | int | None]]:
        """
        Create chunks with metadata.
        """
        chunk_rows = []

        for page in pages:
            text = page.get("text")

            if not text:
                continue

            metadata = page.get("metadata", {})
            source_meta = metadata.get("source", {})
            document_meta = metadata.get("document", {})
            pipeline_meta = metadata.get("pipeline", {})

            source_file = source_meta.get("source_file")

            chunks = self.chunk_text(text)

            for chunk_index, chunk in enumerate(chunks):
                chunk_id = sha256(
                    f"{source_file}|{chunk_index}|{chunk[:100]}".encode("utf-8")
                ).hexdigest()

                chunk_rows.append(
                    {
                        "chunk_id": chunk_id,
                        "content": chunk,
                        "chunk_index": chunk_index,
                        "source_file": source_file,
                        "regulation_title": document_meta.get("title"),
                        "issuing_authority": document_meta.get("issuing_authority"),
                        "publication_date": document_meta.get("publication_date"),
                        "pdf_format": pipeline_meta.get("pdf_format"),
                        "creation_date": pipeline_meta.get("creation_date"),
                        "modified_date": pipeline_meta.get("modified_date"),
                    }
                )

        return chunk_rows
    

class RecursiveChunkingPipeline:
    """
    Pipeline for recursive character chunking of parsed document pages.
    """

    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = self._get_splitter()

    def _get_splitter(self):
        """
        Return configured recursive text splitter.
        """
        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                r"\(\d+\)\n",      # regex expression for articles"
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ], is_separator_regex=[True, False, False, False, False, False]
        )

    def chunk_text(self, text: str) -> list[str]:
        """
        Split text into recursive character chunks.
        """
        return self.splitter.split_text(text)

    def create_chunks(self, pages: list[dict]) -> list[dict[str, str | int | None]]:
        """
        Create chunks with metadata.
        """
        chunk_rows = []

        for page in pages:
            text = page.get("text")

            if not text:
                continue

            metadata = page.get("metadata", {})
            source_meta = metadata.get("source", {})
            document_meta = metadata.get("document", {})
            pipeline_meta = metadata.get("pipeline", {})

            source_file = source_meta.get("source_file")

            chunks = self.chunk_text(text)

            for chunk_index, chunk in enumerate(chunks):
                chunk_id = sha256(
                    f"{source_file}|{chunk_index}|{chunk[:100]}".encode("utf-8")
                ).hexdigest()

                chunk_rows.append(
                    {
                        "chunk_id": chunk_id,
                        "content": chunk,
                        "chunk_index": chunk_index,
                        "source_file": source_file,
                        "regulation_title": document_meta.get("title"),
                        "issuing_authority": document_meta.get("issuing_authority"),
                        "publication_date": document_meta.get("publication_date"),
                        "pdf_format": pipeline_meta.get("pdf_format"),
                        "creation_date": pipeline_meta.get("creation_date"),
                        "modified_date": pipeline_meta.get("modified_date"),
                    }
                )

        return chunk_rows