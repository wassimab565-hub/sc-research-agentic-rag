# src\sc_research_agentic_rag\ui\
import streamlit as st

from sc_research_agentic_rag.ui.client import ApiClient
from sc_research_agentic_rag.ui.config import UiSettings


@st.cache_resource
def get_client() -> ApiClient:
    """One client for all the pages of the session."""
    settings = UiSettings()
    return ApiClient(settings.api_url, settings.timeout)
