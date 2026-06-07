"""
Central configuration for Azure OpenAI connection
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    """
    Azure OpenAI Settings
    """

    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_VERSION: str = "2024-12-01-preview"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = "gpt-4.1"

    # For vector stores later
    #EMBEDDING_DIMENSIONS: int = 3072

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


"""
API Config

"""

import os
from pathlib import Path
from dotenv import load_dotenv


# --- Folders -----------------------------------------------------------------
# BASE_DIR is the project root (the folder this file lives in).
BASE_DIR = Path(__file__).resolve().parent



WEB_DIR = BASE_DIR / "web" # FrontEnd Interface

