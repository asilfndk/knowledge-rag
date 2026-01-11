"""
Integration tests for the full RAG pipeline.
"""

import pytest
from langchain_core.documents import Document


class TestRAGPipeline:
    """RAG Pipeline integration tests."""

    @pytest.fixture
    def sample_documents(self):
        """Sample documents for testing."""
        return [
            Document(
                page_content="Python is a high-level programming language created by Guido van Rossum in 1991.",
                metadata={"source": "python.pdf", "page": 1}
            ),
            Document(
                page_content="LangChain is a framework for developing applications powered by large language models.",
                metadata={"source": "langchain.pdf", "page": 1}
            ),
            Document(
                page_content="Neo4j is a graph database management system developed by Neo4j, Inc.",
                metadata={"source": "neo4j.pdf", "page": 1}
            ),
        ]

    def test_document_loading_and_chunking(self, sample_documents):
        """Tests document processing pipeline."""
        from knowledge_rag.document import TextChunker, ChunkingStrategy

        chunker = TextChunker(
            strategy=ChunkingStrategy.RECURSIVE,
            chunk_size=100,
            chunk_overlap=20,
        )

        chunks = chunker.split_documents(sample_documents)

        assert len(chunks) >= len(sample_documents)
        assert all(hasattr(c, 'metadata') for c in chunks)

    def test_vector_store_add_and_search(self, sample_documents):
        """Tests vector store operations."""
        from knowledge_rag.retrieval import VectorRetriever

        retriever = VectorRetriever(
            collection_name="test_collection",
            persist_directory=None,  # In-memory
        )

        # Add documents
        count = retriever.add_documents(sample_documents)
        assert count == len(sample_documents)

        # Search
        results = retriever.search("What is Python?", k=2)
        assert len(results) > 0
        assert any("Python" in r.content for r in results)

    def test_fusion_with_mock_data(self):
        """Tests fusion with mock data."""
        from knowledge_rag.retrieval.vector import RetrievalResult
        from knowledge_rag.fusion import ContextFusion, FusionStrategy, FusionConfig

        vector_results = [
            RetrievalResult("Python is a programming language.",
                            "doc1", 0.9, {}, "vector"),
            RetrievalResult("Python supports OOP.", "doc2", 0.8, {}, "vector"),
        ]

        graph_results = [
            RetrievalResult(
                "Python --[CREATED_BY]--> Guido", "graph", 1.0, {}, "graph"),
        ]

        fusion = ContextFusion(FusionConfig(
            strategy=FusionStrategy.WEIGHTED,
            vector_weight=0.6,
            graph_weight=0.4,
        ))

        combined = fusion.fuse(vector_results, graph_results)
        context = fusion.to_context_string(combined)

        assert len(combined) == 3
        assert "Python" in context
        assert "Guido" in context


class TestExtractionPipeline:
    """Extraction pipeline integration tests."""

    def test_entity_type_mapping(self):
        """Tests entity type enum."""
        from knowledge_rag.extraction import EntityType, Entity

        entity = Entity(
            name="Python",
            type=EntityType.TECHNOLOGY,
            description="A programming language",
        )

        assert entity.name == "Python"
        assert entity.type == EntityType.TECHNOLOGY
        assert entity.to_dict()["type"] == "technology"

    def test_triple_to_cypher(self):
        """Tests triple to Cypher conversion."""
        from knowledge_rag.extraction import Triple, EntityType

        triple = Triple(
            subject="Python",
            predicate="created_by",
            object="Guido van Rossum",
            subject_type=EntityType.TECHNOLOGY,
            object_type=EntityType.PERSON,
        )

        cypher = triple.to_cypher()

        assert "MERGE" in cypher
        assert "Technology" in cypher
        assert "Person" in cypher
        assert "CREATED_BY" in cypher


class TestKnowledgeGraphSchema:
    """Knowledge Graph schema tests."""

    def test_schema_initialization(self):
        """Tests schema initialization."""
        from knowledge_rag.knowledge_graph import GraphSchema

        schema = GraphSchema()

        assert len(schema.get_node_labels()) > 0
        assert len(schema.get_edge_types()) > 0
        assert "Person" in schema.get_node_labels()
        assert "Technology" in schema.get_node_labels()

    def test_constraint_generation(self):
        """Tests Cypher constraint generation."""
        from knowledge_rag.knowledge_graph import GraphSchema

        schema = GraphSchema()
        constraints = schema.get_all_constraints()

        assert len(constraints) > 0
        assert all("CREATE CONSTRAINT" in c for c in constraints)
