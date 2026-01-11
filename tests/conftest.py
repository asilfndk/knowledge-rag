"""
Pytest fixtures and shared test utilities.
"""

from langchain_core.documents import Document
import pytest
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))


@pytest.fixture
def sample_text():
    """Sample text for testing."""
    return """
    Python is a high-level programming language developed by Guido van Rossum 
    in 1991. It is known for its dynamic type system and automatic memory 
    management.
    """


@pytest.fixture
def sample_documents():
    """Sample documents for testing."""
    return [
        Document(
            page_content="Python is a programming language.",
            metadata={"source": "python.pdf", "page": 1}
        ),
        Document(
            page_content="LangChain is an LLM framework.",
            metadata={"source": "langchain.pdf", "page": 1}
        ),
        Document(
            page_content="Neo4j is a graph database.",
            metadata={"source": "neo4j.pdf", "page": 1}
        ),
    ]


@pytest.fixture
def vector_results():
    """Sample vector results for testing."""
    from knowledge_rag.retrieval.vector import RetrievalResult

    return [
        RetrievalResult(
            content="Python is a high-level language.",
            source="python.pdf",
            score=0.9,
            metadata={},
            retrieval_type="vector",
        ),
        RetrievalResult(
            content="Python uses dynamic type system.",
            source="python.pdf",
            score=0.8,
            metadata={},
            retrieval_type="vector",
        ),
    ]


@pytest.fixture
def graph_results():
    """Sample graph results for testing."""
    from knowledge_rag.retrieval.vector import RetrievalResult

    return [
        RetrievalResult(
            content="Python --[CREATED_BY]--> Guido van Rossum",
            source="knowledge_graph",
            score=1.0,
            metadata={},
            retrieval_type="graph",
        ),
    ]
