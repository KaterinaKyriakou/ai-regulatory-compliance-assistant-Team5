"""
Central configuration for Azure OpenAI connection
"""

from pathlib import Path
from typing import ClassVar
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    # Project Paths
    BASE_DIR: ClassVar[Path] = Path(__file__).resolve().parents[3]
    PDF_PATH: ClassVar[Path] = BASE_DIR / "data" / "32016R0679_EN.pdf"
    CHROMA_PATH: ClassVar[Path] = BASE_DIR / "chroma_db"
    
    # RAG Settings
    COLLECTION_NAME: ClassVar[str] = "pdf_rag_collection"
    TOP_K: ClassVar[int] = 5
    
    # Azure OpenAI Settings
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_VERSION: str = "2024-12-01-preview"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = "gpt-4.1"
    
    EMBEDDING_MODEL_NAME: ClassVar[str] = "text-embedding-3-small"
    
    # API Config
    WEB_DIR: ClassVar[Path] = BASE_DIR / "web" # FrontEnd Interface

    model_config = SettingsConfigDict(
        env_file=".env",        
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )


@lru_cache()  # <--- Singleton
def get_settings() -> Settings:
    return Settings()


# Global settings instance (import this)
settings = get_settings()