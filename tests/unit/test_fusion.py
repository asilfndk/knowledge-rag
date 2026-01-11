"""
Fusion module unit tests.
"""

import pytest

from knowledge_rag.fusion.strategies import (
    ContextFusion,
    FusionStrategy,
    FusionConfig,
)
from knowledge_rag.retrieval.vector import RetrievalResult


class TestFusionConfig:
    """FusionConfig tests."""

    def test_defaults(self):
        """Tests default values."""
        config = FusionConfig()
        assert config.strategy == FusionStrategy.WEIGHTED
        assert config.vector_weight == 0.6
        assert config.graph_weight == 0.4
        assert config.max_results == 10
        assert config.deduplicate is True

    def test_custom_values(self):
        """Tests custom values."""
        config = FusionConfig(
            strategy=FusionStrategy.SIMPLE,
            vector_weight=0.7,
            max_results=5,
        )
        assert config.strategy == FusionStrategy.SIMPLE
        assert config.vector_weight == 0.7
        assert config.max_results == 5


class TestContextFusion:
    """ContextFusion tests."""

    def test_simple_fusion(self, vector_results, graph_results):
        """Tests simple fusion."""
        fusion = ContextFusion(FusionConfig(strategy=FusionStrategy.SIMPLE))
        combined = fusion.fuse(vector_results, graph_results)

        assert len(combined) == len(vector_results) + len(graph_results)

    def test_weighted_fusion_ordering(self, vector_results, graph_results):
        """Tests weighted fusion ordering."""
        fusion = ContextFusion(FusionConfig(
            strategy=FusionStrategy.WEIGHTED,
            vector_weight=0.6,
            graph_weight=0.4,
        ))
        combined = fusion.fuse(vector_results, graph_results)

        # Scores should be in descending order
        scores = [r.score for r in combined]
        assert scores == sorted(scores, reverse=True)

    def test_rrf_fusion(self, vector_results, graph_results):
        """Tests RRF fusion."""
        fusion = ContextFusion(FusionConfig(
            strategy=FusionStrategy.RECIPROCAL_RANK))
        combined = fusion.fuse(vector_results, graph_results)

        assert len(combined) > 0
        assert all(r.retrieval_type == "rrf_fusion" for r in combined)

    def test_interleave_fusion(self, vector_results, graph_results):
        """Tests interleave fusion."""
        fusion = ContextFusion(FusionConfig(
            strategy=FusionStrategy.INTERLEAVE))
        combined = fusion.fuse(vector_results, graph_results)

        assert len(combined) > 0

    def test_deduplication(self):
        """Tests deduplication."""
        duplicate_results = [
            RetrievalResult("Same content", "a.pdf", 0.9, {}, "vector"),
            RetrievalResult("Same content", "b.pdf", 0.8, {}, "vector"),
        ]

        fusion = ContextFusion(FusionConfig(deduplicate=True))
        combined = fusion.fuse(duplicate_results, [])

        assert len(combined) == 1

    def test_max_results_limit(self):
        """Tests max results limit."""
        many_results = [
            RetrievalResult(f"Content {i}", "src", 0.9, {}, "vector")
            for i in range(20)
        ]

        fusion = ContextFusion(FusionConfig(max_results=5))
        combined = fusion.fuse(many_results, [])

        assert len(combined) == 5

    def test_to_context_string_empty(self):
        """Tests empty result context string."""
        fusion = ContextFusion()
        context = fusion.to_context_string([])

        assert "not found" in context.lower() or "no" in context.lower()

    def test_to_context_string_with_results(self, vector_results, graph_results):
        """Tests context string generation."""
        fusion = ContextFusion()
        combined = fusion.fuse(vector_results, graph_results)
        context = fusion.to_context_string(combined)

        assert "Document" in context or "Relationship" in context
        assert len(context) > 0


class TestFusionStrategy:
    """FusionStrategy enum tests."""

    def test_strategies_exist(self):
        """Tests all strategies are defined."""
        assert FusionStrategy.SIMPLE.value == "simple"
        assert FusionStrategy.WEIGHTED.value == "weighted"
        assert FusionStrategy.RECIPROCAL_RANK.value == "rrf"
        assert FusionStrategy.INTERLEAVE.value == "interleave"
