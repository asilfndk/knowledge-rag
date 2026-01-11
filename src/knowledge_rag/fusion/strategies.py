"""Context fusion strategies."""

from enum import Enum
from dataclasses import dataclass
from typing import List, Optional, Dict

from knowledge_rag.retrieval.vector import RetrievalResult
from knowledge_rag.config import get_settings


class FusionStrategy(Enum):
    """Fusion strategies."""
    SIMPLE = "simple"
    WEIGHTED = "weighted"
    RECIPROCAL_RANK = "rrf"
    INTERLEAVE = "interleave"


@dataclass
class FusionConfig:
    """Fusion configuration."""
    strategy: FusionStrategy = FusionStrategy.WEIGHTED
    vector_weight: float = 0.6
    graph_weight: float = 0.4
    max_results: int = 10
    deduplicate: bool = True
    k_constant: int = 60


class ContextFusion:
    """
    Combines vector and graph results.

    Supports 4 strategies:
    - SIMPLE: Simple concatenation
    - WEIGHTED: Weighted scores
    - RRF: Reciprocal Rank Fusion
    - INTERLEAVE: Alternating merge
    """

    def __init__(self, config: Optional[FusionConfig] = None):
        if config is None:
            settings = get_settings()
            config = FusionConfig(
                vector_weight=settings.vector_weight,
                graph_weight=settings.graph_weight,
            )
        self.config = config

    def fuse(
        self,
        vector_results: List[RetrievalResult],
        graph_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Fuses results from both sources."""
        if self.config.strategy == FusionStrategy.SIMPLE:
            return self._simple_fusion(vector_results, graph_results)
        elif self.config.strategy == FusionStrategy.WEIGHTED:
            return self._weighted_fusion(vector_results, graph_results)
        elif self.config.strategy == FusionStrategy.RECIPROCAL_RANK:
            return self._rrf_fusion(vector_results, graph_results)
        elif self.config.strategy == FusionStrategy.INTERLEAVE:
            return self._interleave_fusion(vector_results, graph_results)
        else:
            return self._simple_fusion(vector_results, graph_results)

    def _simple_fusion(
        self,
        vector_results: List[RetrievalResult],
        graph_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        combined = vector_results + graph_results
        if self.config.deduplicate:
            combined = self._deduplicate(combined)
        return combined[:self.config.max_results]

    def _weighted_fusion(
        self,
        vector_results: List[RetrievalResult],
        graph_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        weighted = []

        for r in vector_results:
            weighted.append(RetrievalResult(
                content=r.content,
                source=r.source,
                score=r.score * self.config.vector_weight,
                metadata=r.metadata,
                retrieval_type=r.retrieval_type,
            ))

        for r in graph_results:
            weighted.append(RetrievalResult(
                content=r.content,
                source=r.source,
                score=r.score * self.config.graph_weight,
                metadata=r.metadata,
                retrieval_type=r.retrieval_type,
            ))

        weighted.sort(key=lambda x: x.score, reverse=True)

        if self.config.deduplicate:
            weighted = self._deduplicate(weighted)

        return weighted[:self.config.max_results]

    def _rrf_fusion(
        self,
        vector_results: List[RetrievalResult],
        graph_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        k = self.config.k_constant
        scores: Dict[str, float] = {}
        result_map: Dict[str, RetrievalResult] = {}

        for rank, r in enumerate(vector_results, 1):
            scores[r.content] = scores.get(
                r.content, 0) + (1.0 / (k + rank)) * self.config.vector_weight
            result_map[r.content] = r

        for rank, r in enumerate(graph_results, 1):
            scores[r.content] = scores.get(
                r.content, 0) + (1.0 / (k + rank)) * self.config.graph_weight
            result_map[r.content] = r

        return [
            RetrievalResult(
                content=result_map[c].content,
                source=result_map[c].source,
                score=s,
                metadata=result_map[c].metadata,
                retrieval_type="rrf_fusion",
            )
            for c, s in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ][:self.config.max_results]

    def _interleave_fusion(
        self,
        vector_results: List[RetrievalResult],
        graph_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        interleaved = []
        max_len = max(len(vector_results), len(graph_results))

        for i in range(max_len):
            if i < len(vector_results):
                interleaved.append(vector_results[i])
            if i < len(graph_results):
                interleaved.append(graph_results[i])

        if self.config.deduplicate:
            interleaved = self._deduplicate(interleaved)

        return interleaved[:self.config.max_results]

    def _deduplicate(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        seen = set()
        unique = []
        for r in results:
            key = r.content.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique

    def to_context_string(
        self,
        results: List[RetrievalResult],
        include_source: bool = True,
    ) -> str:
        """Converts results to context string."""
        if not results:
            return "No context information found."

        sections = []

        vector_results = [r for r in results if "vector" in r.retrieval_type]
        if vector_results:
            section = "### Document Information\n"
            for r in vector_results:
                if include_source:
                    section += f"\n[Source: {r.source}]\n"
                section += r.content + "\n"
            sections.append(section)

        graph_results = [r for r in results if "graph" in r.retrieval_type]
        if graph_results:
            section = "### Relationship Information\n"
            for r in graph_results:
                section += f"• {r.content}\n"
            sections.append(section)

        return "\n".join(sections)
