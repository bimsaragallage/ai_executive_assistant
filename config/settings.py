from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """
    Configuration for LangGraph Orchestrator and related modules.
    Automatically loads from `.env`.
    """

    # === API Keys ===
    groq_api_key: str

    # === LLM Settings ===
    llm_model: str = "llama3-groq-70b"

    # === Environment ===
    environment: str = "development"
    log_level: str = "INFO"
    enable_cache: bool = True

    # === MinIO Configuration ===
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_secure: bool = False  # Set True for HTTPS
    minio_bucket_conversations: str = "conversations"
    minio_bucket_cache: str = "retrieval-cache"
    minio_bucket_data: str = "source-data"
    minio_bucket_logs: str = "ai-assistant-logs"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Instantiate settings
settings = Settings()