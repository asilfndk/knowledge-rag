"""
Document module unit tests.
"""

import pytest
from pathlib import Path

from knowledge_rag.document.loader import PDFLoader
from knowledge_rag.document.chunker import TextChunker, ChunkingStrategy
from knowledge_rag.core.exceptions import DocumentError


class TestPDFLoader:
    """PDFLoader tests."""

    def test_init_defaults(self):
        """Tests default values."""
        loader = PDFLoader()
        assert loader.include_metadata is True
        assert loader.page_separator == "\n\n"

    def test_load_nonexistent_file_raises_error(self):
        """Tests error for nonexistent file."""
        loader = PDFLoader()
        with pytest.raises(DocumentError, match="File not found"):
            loader.load("/nonexistent/file.pdf")

    def test_load_non_pdf_raises_error(self, tmp_path):
        """Tests error for non-PDF file."""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("test content")

        loader = PDFLoader()
        with pytest.raises(DocumentError, match="Not a PDF file"):
            loader.load(str(txt_file))

    def test_load_directory_nonexistent_raises_error(self):
        """Tests error for nonexistent directory."""
        loader = PDFLoader()
        with pytest.raises(DocumentError, match="Directory not found"):
            loader.load_directory("/nonexistent/dir")


class TestTextChunker:
    """TextChunker tests."""

    def test_init_defaults(self):
        """Tests default values."""
        chunker = TextChunker()
        assert chunker.strategy == ChunkingStrategy.RECURSIVE
        assert chunker.chunk_size > 0
        assert chunker.chunk_overlap >= 0

    def test_init_with_strategy(self):
        """Tests strategy parameter."""
        chunker = TextChunker(strategy=ChunkingStrategy.FIXED)
        assert chunker.strategy == ChunkingStrategy.FIXED

    def test_split_text_empty_returns_empty(self):
        """Tests empty text returns empty list."""
        chunker = TextChunker()
        assert chunker.split_text("") == []
        assert chunker.split_text("   ") == []

    def test_split_text_short_text(self):
        """Tests short text returns single chunk."""
        chunker = TextChunker(chunk_size=1000)
        chunks = chunker.split_text("Short text.")
        assert len(chunks) >= 1
        assert "Short text" in chunks[0]

    def test_split_text_long_text(self, sample_text):
        """Tests long text returns multiple chunks."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        chunks = chunker.split_text(sample_text)
        assert len(chunks) > 1

    def test_split_documents_empty_returns_empty(self):
        """Tests empty document list."""
        chunker = TextChunker()
        assert chunker.split_documents([]) == []

    def test_split_documents_preserves_metadata(self, sample_documents):
        """Tests metadata is preserved."""
        chunker = TextChunker(chunk_size=1000)
        chunks = chunker.split_documents(sample_documents)

        assert len(chunks) >= len(sample_documents)
        for chunk in chunks:
            assert "source" in chunk.metadata


class TestChunkingStrategy:
    """ChunkingStrategy enum tests."""

    def test_strategies_exist(self):
        """Tests strategies are defined."""
        assert ChunkingStrategy.RECURSIVE.value == "recursive"
        assert ChunkingStrategy.FIXED.value == "fixed"
