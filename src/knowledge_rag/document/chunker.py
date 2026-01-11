"""Text chunking module."""

from enum import Enum
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)

from knowledge_rag.core.exceptions import ChunkingError
from knowledge_rag.config import get_settings


class ChunkingStrategy(Enum):
    """Chunking strategies."""
    RECURSIVE = "recursive"
    FIXED = "fixed"


class TextChunker:
    """
    Splits text into chunks.

    Attributes:
        strategy: Chunking strategy
        chunk_size: Chunk size
        chunk_overlap: Overlap size
    """

    def __init__(
        self,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
    ):
        settings = get_settings()

        self.strategy = strategy
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

        self._splitter = self._create_splitter()

    def _create_splitter(self):
        """Creates the splitter instance."""
        if self.strategy == ChunkingStrategy.RECURSIVE:
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=self.separators,
            )
        elif self.strategy == ChunkingStrategy.FIXED:
            return CharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separator="\n\n",
            )
        else:
            raise ChunkingError(f"Unknown strategy: {self.strategy}")

    def split_text(self, text: str) -> List[str]:
        """
        Splits text into chunks.

        Args:
            text: Text to split

        Returns:
            List[str]: Chunk list
        """
        if not text or not text.strip():
            return []

        return self._splitter.split_text(text)

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Splits documents into chunks.

        Args:
            documents: Document list

        Returns:
            List[Document]: Chunked documents
        """
        if not documents:
            return []

        return self._splitter.split_documents(documents)
