"""
This module defines the AzureEmbeddingModel class, which provides functionality
to generate embeddings for documents and queries using Azure OpenAI embeddings.
In a Databricks environment, this class can be replaced with calls to the
Databricks Foundation Model API.
"""

from openai import AzureOpenAI


class AzureEmbeddingModel:
    """
    Azure OpenAI embedding model.
    
    Later in Databricks, replace this class with:
    - ai_query('databricks-gte-large-en', content)
    - Databricks Foundation Model API
    """

    def __init__(self, model_name: str = "text-embedding-3-large"):
        # Create the Azure OpenAI client.
        # It reads AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT automatically from environment variables.
        self.client = AzureOpenAI()
        self.model_name = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Send all texts in one API call.
        # Each text gets converted to a vector of floats.
        response = self.client.embeddings.create(
            input=texts,
            model=self.model_name,
        )

        # The response contains one embedding per input text in the same order as the input list.
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        # Same as embed_documents but for a single query string.
        # Used at search time when the user asks a question.
        response = self.client.embeddings.create(
            input=[text],
            model=self.model_name,
        )

        return response.data[0].embedding