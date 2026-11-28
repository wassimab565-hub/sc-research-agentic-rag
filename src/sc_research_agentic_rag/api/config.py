# src\sc_research_agentic_rag\api\
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from sc_research_agentic_rag.document_processing.cli import DEFAULT_CHUNKS_DIR, DEFAULT_UPLOADS_DIR


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="API_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8000
    max_upload_mb: int = 50
    uploads_dir: Path = DEFAULT_UPLOADS_DIR
    chunks_dir: Path = DEFAULT_CHUNKS_DIR