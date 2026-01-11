"""Vector retrieval module."""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

from knowledge_rag.core.embeddings import create_embeddings
from knowledge_rag.core.exceptions import VectorStoreError
from knowledge_rag.config import get_settings


@dataclass
class RetrievalResult:
    """Retrieval result."""
    content: str
    source: str
    score: float
    metadata: Dict[str, Any]
    retrieval_type: str

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "source": self.source,
            "score": self.score,
            "metadata": self.metadata,
            "retrieval_type": self.retrieval_type,
        }


class VectorRetriever:
    """
    ChromaDB-based vector retriever.

    Attributes:
        collection_name: Collection name
        persist_directory: Storage directory
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        settings = get_settings()

        self.collection_name = collection_name or settings.chroma_collection
        self.persist_directory = persist_directory or settings.chroma_persist_dir
        self.embedding_model = embedding_model or settings.ollama_embed_model

        self._embeddings = None
        self._vector_store = None

    @property
    def embeddings(self):
        """Lazy loading embeddings."""
        if self._embeddings is None:
            self._embeddings = create_embeddings(model=self.embedding_model)
        return self._embeddings

    @property
    def vector_store(self) -> Chroma:
        """Lazy loading vector store."""
        if self._vector_store is None:
            self._vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )
        return self._vector_store

    def add_documents(self, documents: List[Document]) -> int:
        """
        Adds documents.

        Args:
            documents: Document list

        Returns:
            int: Number added
        """
        if not documents:
            return 0

        self.vector_store.add_documents(documents)
        return len(documents)

    def search(
        self,
        query: str,
        k: Optional[int] = None,
        filter: Optional[Dict] = None,
    ) -> List[RetrievalResult]:
        """
        Performs similarity search.

        Args:
            query: Search query
            k: Number of results
            filter: Metadata filter

        Returns:
            List[RetrievalResult]: Results
        """
        settings = get_settings()
        k = k or settings.retrieval_k

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter,
        )

        return [
            RetrievalResult(
                content=doc.page_content,
                source=doc.metadata.get("source", "unknown"),
                score=1 - score,
                metadata=doc.metadata,
                retrieval_type="vector",
            )
            for doc, score in results
        ]

    def get_retriever(self, k: Optional[int] = None):
        """Returns LangChain retriever."""
        settings = get_settings()
        return self.vector_store.as_retriever(
            search_kwargs={"k": k or settings.retrieval_k}
        )
