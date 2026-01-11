"""LLM factory."""

from typing import Optional
from langchain_ollama import OllamaLLM

from knowledge_rag.config import get_settings


def create_llm(
    model: Optional[str] = None,
    temperature: float = 0.1,
    base_url: Optional[str] = None,
) -> OllamaLLM:
    """
    Creates an Ollama LLM instance.

    Args:
        model: Model name (default: from settings)
        temperature: Creativity level
        base_url: Ollama API URL

    Returns:
        OllamaLLM instance
    """
    settings = get_settings()

    return OllamaLLM(
        model=model or settings.ollama_model,
        base_url=base_url or settings.ollama_base_url,
        temperature=temperature,
    )
