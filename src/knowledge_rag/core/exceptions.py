"""
Custom exception classes.

Domain-specific exceptions for error handling.
"""


class KnowledgeRAGError(Exception):
    """Base KnowledgeRAG exception class."""

    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class DocumentError(KnowledgeRAGError):
    """Document processing errors."""
    pass


class ChunkingError(DocumentError):
    """Chunking operation errors."""
    pass


class RetrievalError(KnowledgeRAGError):
    """Retrieval operation errors."""
    pass


class VectorStoreError(RetrievalError):
    """Vector store errors."""
    pass


class ExtractionError(KnowledgeRAGError):
    """Entity/Relation extraction errors."""
    pass


class GraphError(KnowledgeRAGError):
    """Knowledge Graph operation errors."""
    pass


class ConnectionError(GraphError):
    """Neo4j connection errors."""
    pass


class ConfigurationError(KnowledgeRAGError):
    """Configuration errors."""
    pass
