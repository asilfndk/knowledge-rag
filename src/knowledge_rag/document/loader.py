"""PDF loading module."""

from pathlib import Path
from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from pypdf import PdfReader

from knowledge_rag.core.exceptions import DocumentError


class PDFLoader:
    """
    Extracts text from PDF files.

    Attributes:
        include_metadata: Include document metadata
        page_separator: Page separator string
    """

    def __init__(
        self,
        include_metadata: bool = True,
        page_separator: str = "\n\n",
    ):
        self.include_metadata = include_metadata
        self.page_separator = page_separator

    def load(self, file_path: str) -> List[Document]:
        """
        Loads a PDF file.

        Args:
            file_path: Path to PDF file

        Returns:
            List[Document]: Page-based documents

        Raises:
            DocumentError: If file cannot be read
        """
        path = Path(file_path)

        if not path.exists():
            raise DocumentError(f"File not found: {file_path}")

        if path.suffix.lower() != ".pdf":
            raise DocumentError(f"Not a PDF file: {file_path}")

        try:
            reader = PdfReader(str(path))
            documents = []

            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""

                if not text.strip():
                    continue

                metadata = {"source": path.name, "page": i + 1}

                if self.include_metadata and reader.metadata:
                    if reader.metadata.title:
                        metadata["title"] = reader.metadata.title
                    if reader.metadata.author:
                        metadata["author"] = reader.metadata.author

                documents.append(
                    Document(page_content=text, metadata=metadata))

            return documents

        except Exception as e:
            raise DocumentError(f"PDF reading error: {e}", {"file": file_path})

    def load_directory(
        self,
        directory: str,
        recursive: bool = False,
    ) -> List[Document]:
        """
        Loads all PDFs from a directory.

        Args:
            directory: Directory path
            recursive: Search subdirectories

        Returns:
            List[Document]: All documents
        """
        path = Path(directory)

        if not path.is_dir():
            raise DocumentError(f"Directory not found: {directory}")

        pattern = "**/*.pdf" if recursive else "*.pdf"
        documents = []

        for pdf_path in path.glob(pattern):
            try:
                docs = self.load(str(pdf_path))
                documents.extend(docs)
            except DocumentError:
                continue

        return documents
