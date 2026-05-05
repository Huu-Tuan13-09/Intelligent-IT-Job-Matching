"""
Unit Tests – Module 1: CV Ingestion Pipeline (src/ingestion.py).

Tests cover:
    - PDF text extraction with valid, corrupt, and missing files
    - Semantic chunking output type, metadata completeness, and constraints
    - Batch ingestion logic (empty directory, duplicate skipping)

All tests that touch the SemanticChunker mock it out to avoid
downloading HuggingFace models during the test run.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.ingestion import (
    chunk_documents,
    ingest_all_cvs,
    load_pdf,
)


# ─── Helpers ───────────────────────────────────────────────────────────────────


def _make_minimal_pdf(path: Path, text: str = "Test candidate content.") -> None:
    """Create a minimal valid PDF at *path* using PyMuPDF."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    doc.save(str(path))
    doc.close()


# ─── TestLoadPdf ───────────────────────────────────────────────────────────────


class TestLoadPdf:
    """Tests for the two-layer PDF text extraction strategy."""

    def test_missing_file_raises_file_not_found_error(self, tmp_path: Path) -> None:
        """load_pdf must raise FileNotFoundError for a non-existent path."""
        missing = tmp_path / "ghost.pdf"
        with pytest.raises(FileNotFoundError, match="not found"):
            load_pdf(missing)

    def test_valid_pdf_returns_non_empty_string(self, tmp_path: Path) -> None:
        """load_pdf must return a non-empty string for a readable PDF."""
        pdf_path = tmp_path / "valid_cv.pdf"
        _make_minimal_pdf(pdf_path, "John Doe\nPython Developer\n5 years experience")

        result = load_pdf(pdf_path)

        assert isinstance(result, str)
        assert len(result.strip()) > 0

    def test_corrupt_pdf_raises_value_error(self, tmp_path: Path) -> None:
        """load_pdf must raise ValueError when both parsers fail to extract text."""
        corrupt = tmp_path / "corrupt.pdf"
        corrupt.write_bytes(b"THIS IS NOT A VALID PDF FILE CONTENT 12345")

        with pytest.raises(ValueError, match="Could not extract"):
            load_pdf(corrupt)

    def test_pymupdf_fallback_is_used_when_pdfplumber_returns_none(
        self, tmp_path: Path
    ) -> None:
        """When pdfplumber returns None, PyMuPDF fallback must be attempted."""
        pdf_path = tmp_path / "fallback.pdf"
        _make_minimal_pdf(pdf_path, "Fallback candidate text.")

        with patch("src.ingestion._extract_with_pdfplumber", return_value=None):
            result = load_pdf(pdf_path)

        assert isinstance(result, str)
        assert len(result.strip()) > 0


# ─── TestChunkDocuments ────────────────────────────────────────────────────────


class TestChunkDocuments:
    """Tests for the semantic chunking logic."""

    _SAMPLE_TEXT = (
        "Jane Smith is a Senior Software Engineer with 7 years of experience in "
        "Python, Django, and AWS. She has led backend teams of up to 10 engineers "
        "and holds an AWS Solutions Architect certification. Her recent projects "
        "include a microservices migration and a real-time data pipeline using Kafka."
    )

    def _mock_chunker(self, content: str) -> MagicMock:
        """Return a mock SemanticChunker that produces a single chunk."""
        mock = MagicMock()
        mock.create_documents.return_value = [Document(page_content=content)]
        return mock

    def test_returns_list_of_documents(self) -> None:
        """chunk_documents must return a non-empty list of Document objects."""
        with patch("src.ingestion._get_semantic_chunker") as mock_factory:
            mock_factory.return_value = self._mock_chunker(self._SAMPLE_TEXT)
            result = chunk_documents(self._SAMPLE_TEXT, "jane_smith.pdf", page_count=2)

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(doc, Document) for doc in result)

    def test_metadata_completeness(self) -> None:
        """Every chunk must contain all required metadata keys."""
        required_keys = {"source", "chunk_index", "chunk_length", "page_count", "total_chunks"}

        with patch("src.ingestion._get_semantic_chunker") as mock_factory:
            mock_factory.return_value = self._mock_chunker(self._SAMPLE_TEXT)
            result = chunk_documents(self._SAMPLE_TEXT, "alice.pdf", page_count=1)

        for doc in result:
            missing = required_keys - set(doc.metadata.keys())
            assert not missing, f"Chunk is missing metadata keys: {missing}"

    def test_source_metadata_matches_input(self) -> None:
        """The 'source' metadata field must exactly match the provided source_name."""
        with patch("src.ingestion._get_semantic_chunker") as mock_factory:
            mock_factory.return_value = self._mock_chunker(self._SAMPLE_TEXT)
            result = chunk_documents(self._SAMPLE_TEXT, "bob_chen_cv.pdf")

        assert all(doc.metadata["source"] == "bob_chen_cv.pdf" for doc in result)

    def test_all_chunks_meet_minimum_length(self) -> None:
        """Every chunk's content must be at least 50 characters long."""
        with patch("src.ingestion._get_semantic_chunker") as mock_factory:
            mock_factory.return_value = self._mock_chunker(self._SAMPLE_TEXT)
            result = chunk_documents(self._SAMPLE_TEXT, "carlos.pdf")

        for doc in result:
            assert len(doc.page_content) >= 50, (
                f"Chunk too short ({len(doc.page_content)} chars): '{doc.page_content[:80]}'"
            )

    def test_empty_text_raises_value_error(self) -> None:
        """chunk_documents must raise ValueError when passed empty or whitespace-only text."""
        with pytest.raises(ValueError, match="empty text"):
            chunk_documents("   \n\t  ", "empty.pdf")

    def test_chunk_indices_are_sequential(self) -> None:
        """chunk_index metadata must form a 0-based sequential sequence."""
        texts = [f"Section {i}: detailed content about skill block number {i}." for i in range(3)]

        with patch("src.ingestion._get_semantic_chunker") as mock_factory:
            mock = MagicMock()
            mock.create_documents.return_value = [Document(page_content=t) for t in texts]
            mock_factory.return_value = mock

            result = chunk_documents(" ".join(texts), "sequential.pdf")

        indices = [doc.metadata["chunk_index"] for doc in result]
        assert indices == list(range(len(result)))

    def test_chunk_length_metadata_matches_content(self) -> None:
        """The 'chunk_length' metadata value must equal len(page_content)."""
        with patch("src.ingestion._get_semantic_chunker") as mock_factory:
            mock_factory.return_value = self._mock_chunker(self._SAMPLE_TEXT)
            result = chunk_documents(self._SAMPLE_TEXT, "length_check.pdf")

        for doc in result:
            assert doc.metadata["chunk_length"] == len(doc.page_content)


# ─── TestIngestAllCvs ──────────────────────────────────────────────────────────


class TestIngestAllCvs:
    """Tests for the batch directory ingestion function."""

    def test_empty_directory_returns_empty_list(self, tmp_path: Path) -> None:
        """ingest_all_cvs must return an empty list when no PDF files are present."""
        result = ingest_all_cvs(cv_dir=tmp_path)

        assert result == []

    def test_nonexistent_directory_is_created_and_returns_empty(
        self, tmp_path: Path
    ) -> None:
        """ingest_all_cvs must create the directory if it doesn't exist and return []."""
        new_dir = tmp_path / "new_cv_folder"
        assert not new_dir.exists()

        result = ingest_all_cvs(cv_dir=new_dir)

        assert new_dir.exists()
        assert result == []

    def test_already_ingested_file_is_skipped(self, tmp_path: Path) -> None:
        """Files listed in skip_sources must be entirely skipped."""
        pdf_path = tmp_path / "already_done.pdf"
        _make_minimal_pdf(pdf_path, "Already indexed candidate.")

        result = ingest_all_cvs(cv_dir=tmp_path, skip_sources=["already_done.pdf"])

        assert result == []

    def test_corrupt_pdf_is_skipped_gracefully(self, tmp_path: Path) -> None:
        """A corrupt PDF should be logged and skipped without crashing the batch."""
        corrupt = tmp_path / "bad_file.pdf"
        corrupt.write_bytes(b"Not a real PDF")

        # Should not raise — should silently skip and return empty
        result = ingest_all_cvs(cv_dir=tmp_path)

        assert isinstance(result, list)

    def test_valid_pdf_produces_documents(self, tmp_path: Path) -> None:
        """A valid PDF in the directory must produce at least one Document chunk."""
        pdf_path = tmp_path / "good_cv.pdf"
        long_text = (
            "Maria Santos is a Full Stack Developer with 6 years of experience. "
            "Skills include React, TypeScript, Node.js, PostgreSQL, and Docker. "
            "She has a BSc in Computer Science and is AWS Cloud Practitioner certified. "
            "Previous roles include Senior Engineer at TechCorp and Lead Developer at StartupXYZ."
        )
        _make_minimal_pdf(pdf_path, long_text)

        with patch("src.ingestion._get_semantic_chunker") as mock_factory:
            mock = MagicMock()
            mock.create_documents.return_value = [Document(page_content=long_text)]
            mock_factory.return_value = mock

            result = ingest_all_cvs(cv_dir=tmp_path)

        assert len(result) >= 1
        assert result[0].metadata["source"] == "good_cv.pdf"
