"""
Unit Tests – Module 2: ChromaDB Vector Storage (src/storage.py).

Tests cover:
    - store_documents: validation error on empty input, correct delegation to add_documents
    - get_all_sources: deduplication, sorting, graceful error handling
    - get_document_count: correct count return and graceful error fallback

All ChromaDB interactions are mocked to avoid requiring a live database
during the test run.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.storage import get_all_sources, get_document_count, store_documents


# ─── TestStoreDocuments ────────────────────────────────────────────────────────


class TestStoreDocuments:
    """Tests for the document storage (embedding + upsert) function."""

    def test_empty_documents_raises_value_error(self, tmp_path: Path) -> None:
        """store_documents must raise ValueError when given an empty list."""
        with pytest.raises(ValueError, match="No documents"):
            store_documents([], persist_dir=tmp_path)

    def test_add_documents_is_called_with_correct_args(self, tmp_path: Path) -> None:
        """store_documents must delegate to vectorstore.add_documents with the input list."""
        docs = [
            Document(
                page_content="Alice Wong – Machine Learning Engineer, 4 years Python.",
                metadata={"source": "alice.pdf", "chunk_index": 0},
            ),
            Document(
                page_content="Skills: PyTorch, scikit-learn, Pandas, AWS SageMaker.",
                metadata={"source": "alice.pdf", "chunk_index": 1},
            ),
        ]

        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_get_vs.return_value = mock_vs

            store_documents(docs, persist_dir=tmp_path)

            mock_vs.add_documents.assert_called_once_with(docs)

    def test_chromadb_failure_raises_runtime_error(self, tmp_path: Path) -> None:
        """store_documents must re-raise ChromaDB errors as RuntimeError."""
        docs = [Document(page_content="Test content.", metadata={"source": "test.pdf"})]

        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_vs.add_documents.side_effect = Exception("ChromaDB connection refused")
            mock_get_vs.return_value = mock_vs

            with pytest.raises(RuntimeError, match="ChromaDB add_documents failed"):
                store_documents(docs, persist_dir=tmp_path)

    def test_single_document_is_stored_successfully(self, tmp_path: Path) -> None:
        """store_documents must complete without error for a single valid Document."""
        docs = [
            Document(
                page_content="Carlos Mendez – DevOps with 5 years Kubernetes and Terraform.",
                metadata={"source": "carlos.pdf", "chunk_index": 0},
            )
        ]

        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_get_vs.return_value = mock_vs

            # Must not raise
            store_documents(docs, persist_dir=tmp_path)


# ─── TestGetAllSources ─────────────────────────────────────────────────────────


class TestGetAllSources:
    """Tests for the existing-source retrieval function."""

    def test_returns_sorted_deduplicated_list(self, tmp_path: Path) -> None:
        """get_all_sources must return a sorted list with duplicate filenames removed."""
        mock_metadatas = [
            {"source": "cv_charlie.pdf", "chunk_index": 0},
            {"source": "cv_alice.pdf", "chunk_index": 0},
            {"source": "cv_charlie.pdf", "chunk_index": 1},  # intentional duplicate
            {"source": "cv_bob.pdf", "chunk_index": 0},
        ]

        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_vs._collection.get.return_value = {"metadatas": mock_metadatas}
            mock_get_vs.return_value = mock_vs

            result = get_all_sources(persist_dir=tmp_path)

        assert result == ["cv_alice.pdf", "cv_bob.pdf", "cv_charlie.pdf"]

    def test_returns_empty_list_on_database_error(self, tmp_path: Path) -> None:
        """get_all_sources must return [] gracefully when ChromaDB raises an exception."""
        with patch("src.storage.get_vectorstore", side_effect=Exception("DB unavailable")):
            result = get_all_sources(persist_dir=tmp_path)

        assert result == []

    def test_returns_empty_list_for_empty_collection(self, tmp_path: Path) -> None:
        """get_all_sources must return [] when the collection contains no documents."""
        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_vs._collection.get.return_value = {"metadatas": []}
            mock_get_vs.return_value = mock_vs

            result = get_all_sources(persist_dir=tmp_path)

        assert result == []

    def test_ignores_metadatas_missing_source_key(self, tmp_path: Path) -> None:
        """Metadata entries without a 'source' key must be ignored."""
        mock_metadatas = [
            {"chunk_index": 0},          # no 'source'
            {"source": ""},              # empty source
            {"source": "valid_cv.pdf"},  # valid
        ]

        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_vs._collection.get.return_value = {"metadatas": mock_metadatas}
            mock_get_vs.return_value = mock_vs

            result = get_all_sources(persist_dir=tmp_path)

        assert result == ["valid_cv.pdf"]


# ─── TestGetDocumentCount ──────────────────────────────────────────────────────


class TestGetDocumentCount:
    """Tests for the collection size query function."""

    def test_returns_correct_count(self, tmp_path: Path) -> None:
        """get_document_count must return the integer count from the collection."""
        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_vs._collection.count.return_value = 42
            mock_get_vs.return_value = mock_vs

            result = get_document_count(persist_dir=tmp_path)

        assert result == 42

    def test_returns_zero_on_error(self, tmp_path: Path) -> None:
        """get_document_count must return 0 gracefully when ChromaDB raises."""
        with patch("src.storage.get_vectorstore", side_effect=Exception("Connection lost")):
            result = get_document_count(persist_dir=tmp_path)

        assert result == 0

    def test_returns_zero_for_empty_collection(self, tmp_path: Path) -> None:
        """get_document_count must return 0 for an empty collection."""
        with patch("src.storage.get_vectorstore") as mock_get_vs:
            mock_vs = MagicMock()
            mock_vs._collection.count.return_value = 0
            mock_get_vs.return_value = mock_vs

            result = get_document_count(persist_dir=tmp_path)

        assert result == 0
