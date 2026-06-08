"""
This module defines the AzureEmbeddingModel class, which provides functionality
to generate embeddings for documents and queries using Azure OpenAI embeddings.
In a Databricks environment, this class can be replaced with calls to the
Databricks Foundation Model API.
"""

from openai import AzureOpenAI
from src.team5Rag.core.config import settings

# Local
from sentence_transformers import SentenceTransformer


class AzureEmbeddingModel:
    """
    Azure OpenAI embedding model.
    
    Later in Databricks, replace this class with:
    - ai_query('databricks-gte-large-en', content)
    - Databricks Foundation Model API
    """

    def __init__(self):
        # Create the Azure OpenAI client.
        # self.client = AzureOpenAI(
        #     api_key=settings.AZURE_OPENAI_API_KEY,
        #     azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        #     api_version=settings.AZURE_OPENAI_API_VERSION
        # )
        # self.model_name = settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
        
        # Local
        self.model_name = settings.EMBEDDING_MODEL_NAME
        self.model = SentenceTransformer(self.model_name)

    ################  Azure #############################
    
    # def embed_documents(self, texts: list[str]) -> list[list[float]]:
    #     # Send all texts in one API call.
    #     # Each text gets converted to a vector of floats.
    #     response = self.client.embeddings.create(
    #         input=texts,
    #         model=self.model_name,
    #     )

    #     # The response contains one embedding per input text in the same order as the input list.
    #     return [item.embedding for item in response.data]

    # def embed_query(self, text: str) -> list[float]:
    #     # Same as embed_documents but for a single query string.
    #     # Used at search time when the user asks a question.
    #     response = self.client.embeddings.create(
    #         input=[text],
    #         model=self.model_name,
    #     )

    #     return response.data[0].embedding
    
    ############# Local #################
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
        )

        return embedding.tolist()