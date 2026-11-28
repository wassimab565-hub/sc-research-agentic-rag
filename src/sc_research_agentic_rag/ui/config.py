# src\sc_research_agentic_rag\ui\
from pydantic_settings import BaseSettings, SettingsConfigDict


class UiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UI_", env_file=".env", extra="ignore")

    api_url: str = "http://127.0.0.1:8000"
    timeout: float = 600.0  # longer than the LLM timeout of the API (300 s): the UI must not give up first
