"""Embeddings factory."""

from typing import Optional
from langchain_ollama import OllamaEmbeddings

from knowledge_rag.config import get_settings


def create_embeddings(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> OllamaEmbeddings:
    """
    Creates an Ollama Embeddings instance.

    Args:
        model: Model name (default: from settings)
        base_url: Ollama API URL

    Returns:
        OllamaEmbeddings instance
    """
    settings = get_settings()

    return OllamaEmbeddings(
        model=model or settings.ollama_embed_model,
        base_url=base_url or settings.ollama_base_url,
    )
