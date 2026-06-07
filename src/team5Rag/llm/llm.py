"""
This module defines the AzureOpenAIChatLLM class, which provides functionality to generate responses using
Azure OpenAI's chat models via the LangChain library. The class is designed to be easily replaceable with other LLM implementations in the future, such as Databricks Foundation Models or other Azure OpenAI deployments.
"""

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.team5Rag.core.config import settings


class AzureOpenAIChatLLM:
    """
    Azure OpenAI implementation using LangChain.

    Environment Variables:

    AZURE_OPENAI_ENDPOINT
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_API_VERSION
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT
    """

    def __init__(self):
        self.client = AzureChatOpenAI(
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            openai_api_key=settings.AZURE_OPENAI_API_KEY,
            openai_api_version=settings.AZURE_OPENAI_API_VERSION,
            azure_deployment=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            temperature=0,
        )

    def generate(self, question: str, context: str) -> str:
        prompt = f"""
                    You are an expert in European Union financial regulation and compliance.

                    You have been provided with excerpts from official EU regulatory documents including
                    GDPR, DORA, MiFID II, PSD2, AML Directives, EBA Guidelines, and ECB supervisory requirements.

                    Your task is to answer the question below using ONLY the provided context.
                    Do not use any prior knowledge or make assumptions beyond what is written in the context.
                    If the answer cannot be found in the context, respond with:
                    "The provided documents do not contain sufficient information to answer this question."

                    When answering:
                    - Be precise and reference the specific regulation or article when possible (e.g. "According to Article 5 of GDPR...")
                    - If multiple regulations are relevant, address each one separately
                    - Use clear, professional language suitable for compliance officers and legal teams

                    Question:
                    {question}

                    Context:
                    {context}
                    """

        response = self.client.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a regulatory compliance assistant for EU financial institutions. "
                        "You answer exclusively from the retrieved regulatory document context. "
                        "You never speculate, hallucinate, or draw on knowledge outside the provided excerpts. "
                        "Your answers must be accurate, traceable, and suitable for use in compliance decisions."
                    )
                ),
                HumanMessage(content=prompt),
            ]
        )

        return response.content