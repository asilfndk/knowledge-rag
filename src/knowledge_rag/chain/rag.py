"""KnowledgeRAG chain."""

from dataclasses import dataclass
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from knowledge_rag.core.llm import create_llm
from knowledge_rag.retrieval import VectorRetriever, GraphRetriever, RetrievalResult
from knowledge_rag.fusion import ContextFusion, FusionStrategy, FusionConfig
from knowledge_rag.config import get_settings


@dataclass
class RAGResponse:
    """RAG response."""
    answer: str
    sources: List[str]
    vector_results: List[RetrievalResult]
    graph_results: List[RetrievalResult]
    context: str


class KnowledgeRAGChain:
    """
    Full KnowledgeRAG chain.

    Vector + Graph retrieval → Fusion → LLM → Answer
    """

    RAG_PROMPT = """You are a helpful assistant. Answer the question using the context below.

{context}

---

Question: {question}

Answer:"""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        fusion_strategy: FusionStrategy = FusionStrategy.WEIGHTED,
    ):
        settings = get_settings()

        self.vector_retriever = VectorRetriever(
            persist_directory=persist_directory,
        )

        self.graph_retriever = GraphRetriever()

        self.fusion = ContextFusion(FusionConfig(
            strategy=fusion_strategy,
            vector_weight=settings.vector_weight,
            graph_weight=settings.graph_weight,
        ))

        self._llm = None

    @property
    def llm(self):
        """Lazy loading LLM."""
        if self._llm is None:
            self._llm = create_llm(temperature=0.1)
        return self._llm

    def add_documents(self, documents: List[Document]) -> int:
        """Adds documents."""
        return self.vector_retriever.add_documents(documents)

    def ask(
        self,
        question: str,
        k_vector: Optional[int] = None,
        k_graph: int = 5,
        include_graph: bool = True,
    ) -> RAGResponse:
        """
        Asks a question and answers using hybrid RAG.

        Args:
            question: Question
            k_vector: Number of vector results
            k_graph: Number of graph results
            include_graph: Include graph retrieval

        Returns:
            RAGResponse: Answer and details
        """
        settings = get_settings()
        k_vector = k_vector or settings.retrieval_k

        # 1. Vector Retrieval
        vector_results = self.vector_retriever.search(question, k=k_vector)

        # 2. Graph Retrieval
        graph_results = []
        if include_graph:
            graph_results = self.graph_retriever.search(
                question, limit=k_graph)

        # 3. Fusion
        combined = self.fusion.fuse(vector_results, graph_results)
        context = self.fusion.to_context_string(combined)

        # 4. LLM Generation
        prompt = ChatPromptTemplate.from_template(self.RAG_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        answer = chain.invoke({
            "context": context,
            "question": question,
        })

        sources = list(set(r.source for r in combined))

        return RAGResponse(
            answer=answer,
            sources=sources,
            vector_results=vector_results,
            graph_results=graph_results,
            context=context,
        )

    def ask_simple(self, question: str) -> str:
        """Returns simple answer."""
        return self.ask(question).answer
