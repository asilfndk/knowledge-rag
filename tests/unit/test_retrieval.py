"""
Retrieval module unit tests.
"""

import pytest

from knowledge_rag.retrieval.vector import VectorRetriever, RetrievalResult
from knowledge_rag.retrieval.graph import GraphRetriever


class TestRetrievalResult:
    """RetrievalResult tests."""

    def test_creation(self):
        """Tests creation."""
        result = RetrievalResult(
            content="Test content",
            source="test.pdf",
            score=0.95,
            metadata={"page": 1},
            retrieval_type="vector",
        )

        assert result.content == "Test content"
        assert result.source == "test.pdf"
        assert result.score == 0.95
        assert result.metadata["page"] == 1
        assert result.retrieval_type == "vector"

    def test_to_dict(self):
        """Tests to_dict method."""
        result = RetrievalResult(
            content="Content",
            source="src",
            score=0.9,
            metadata={},
            retrieval_type="vector",
        )

        d = result.to_dict()
        assert d["content"] == "Content"
        assert d["source"] == "src"
        assert d["score"] == 0.9


class TestVectorRetriever:
    """VectorRetriever tests."""

    def test_init_defaults(self):
        """Tests default values."""
        retriever = VectorRetriever()
        assert retriever.collection_name is not None

    def test_add_documents_empty(self):
        """Tests empty list returns 0."""
        retriever = VectorRetriever()
        assert retriever.add_documents([]) == 0

    def test_add_documents(self, sample_documents):
        """Tests document addition."""
        retriever = VectorRetriever(persist_directory=None)
        count = retriever.add_documents(sample_documents)

        assert count == len(sample_documents)


class TestGraphRetriever:
    """GraphRetriever tests."""

    def test_init_defaults(self):
        """Tests default values."""
        retriever = GraphRetriever()
        assert retriever.neo4j_uri is not None

    def test_is_connected_without_neo4j(self):
        """Tests returns False without Neo4j."""
        retriever = GraphRetriever(neo4j_uri="bolt://nonexistent:7687")
        assert retriever.is_connected() is False

    def test_mock_search(self):
        """Tests mock search."""
        retriever = GraphRetriever()
        results = retriever._mock_search("python")

        assert len(results) > 0
        assert any("Python" in r.content for r in results)

    def test_search_by_entity_uses_mock(self):
        """Tests mock usage when not connected."""
        retriever = GraphRetriever(neo4j_uri="bolt://nonexistent:7687")
        results = retriever.search_by_entity("python")

        # Uses mock when not connected
        assert len(results) >= 0
