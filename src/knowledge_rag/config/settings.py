"""
Centralized configuration management.

Uses Pydantic Settings for type-safe configuration.
Supports environment variables and .env files.
"""

from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application configuration."""

    # Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434", description="Ollama API URL")
    ollama_model: str = Field(default="deepseek-r1",
                              description="LLM model name")
    ollama_embed_model: str = Field(
        default="nomic-embed-text", description="Embedding model name")

    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687",
                           description="Neo4j connection URI")
    neo4j_username: str = Field(default="neo4j", description="Neo4j username")
    neo4j_password: str = Field(
        default="knowledge_rag_2024", description="Neo4j password")
    neo4j_database: str = Field(
        default="neo4j", description="Neo4j database name")

    # ChromaDB
    chroma_persist_dir: Optional[str] = Field(
        default=None, description="ChromaDB storage directory")
    chroma_collection: str = Field(
        default="knowledge_rag", description="ChromaDB collection name")

    # RAG
    chunk_size: int = Field(default=800, description="Chunk size")
    chunk_overlap: int = Field(default=150, description="Chunk overlap")
    retrieval_k: int = Field(
        default=5, description="Number of retrieval results")

    # Fusion
    vector_weight: float = Field(
        default=0.6, ge=0, le=1, description="Vector result weight")
    graph_weight: float = Field(
        default=0.4, ge=0, le=1, description="Graph result weight")

    model_config = {
        "env_prefix": "",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


@lru_cache
def get_settings() -> Settings:
    """Singleton settings instance."""
    return Settings()
