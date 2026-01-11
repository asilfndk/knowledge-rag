"""
KnowledgeRAG - Hybrid Retrieval-Augmented Generation

A vector + graph-based hybrid RAG system.
"""

__version__ = "1.0.0"
__author__ = "KnowledgeRAG Team"

from knowledge_rag.config.settings import Settings
from knowledge_rag.chain.rag import KnowledgeRAGChain

__all__ = [
    "Settings",
    "KnowledgeRAGChain",
]
