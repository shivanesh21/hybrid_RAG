"""Module 9: FastAPI serving layer for the hybrid RAG pipeline."""

from hybrid_rag.api.app import API_VERSION, create_app
from hybrid_rag.api.config import APISettings, load_api_settings
from hybrid_rag.api.container import APIContainer

__all__ = [
    "API_VERSION",
    "APIContainer",
    "APISettings",
    "create_app",
    "load_api_settings",
]
