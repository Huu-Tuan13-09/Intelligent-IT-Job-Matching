"""
Unit Tests – Module 3: Hybrid Retrieval Pipeline (src/retrieval.py).

Tests cover:
    - _tokenize: basic tokenisation, case normalisation, empty input
    - reciprocal_rank_fusion: merging, scoring correctness, deduplication, order preservation
    - hybrid_search: empty DB guard, delegation to sub-functions (mocked)

All ChromaDB and search calls are mocked to run tests in isolation.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.retrieval import (
    _tokenize,
    hybrid_search,
    reciprocal_rank_fusion,
)


# ─── Helpers ───────────────────────────────────────────────────────────────────


def _doc(source: str, content: str) -> Document:
    """Construct a minimal Document with source metadata for testing."""
    return Document(page_content=content, metadata={"source": source})


# ─── TestTokenize ──────────────────────────────────────────────────────────────


class TestTokenize:
    """Tests for the BM25 tokenisation helper."""

    def test_splits_into_lowercase_tokens(self) -> None:
        """Tokens must be lowercase alphanumeric words."""
        result = _tokenize("Python 3.10 Developer — AWS, Docker!")
        assert "python" in result
        assert "aws" in result
        assert "docker" in result

    def test_all_tokens_are_lowercase(self) -> None:
        """All tokens must be in lowercase regardless of input case."""
        result = _tokenize("FastAPI KUBERNETES React TypeScript")
        assert all(t == t.lower() for t in result)

    def test_empty_string_returns_empty_list(self) -> None:
        """An empty input must produce an empty token list."""
        assert _tokenize("") == []

    def test_whitespace_only_returns_empty_list(self) -> None:
        """Whitespace-only input must produce an empty token list."""
        assert _tokenize("   \t\n  ") == []

    def test_handles_special_characters(self) -> None:
        """Special characters must not appear as tokens."""
        result = _tokenize("C++ / Node.js @ AWS — 2024!")
        for token in result:
            assert token.isalnum(), f"Non-alphanumeric token found: '{token}'"

    def test_numeric_tokens_are_included(self) -> None:
        """Numeric strings should be included as tokens."""
        result = _tokenize("Python 3 years experience 2019")
        assert "3" in result
        assert "2019" in result


# ─── TestReciprocalRankFusion ──────────────────────────────────────────────────


class TestReciprocalRankFusion:
    """Tests for the Reciprocal Rank Fusion (RRF) algorithm."""

    def test_combines_all_unique_documents(self) -> None:
        """RRF output must include all unique documents from all input lists."""
        list_a = [
            _doc("alpha.pdf", "Python expert with 5 years backend experience"),
            _doc("beta.pdf", "Java developer with Spring Boot and Kafka skills"),
        ]
        list_b = [
            _doc("gamma.pdf", "DevOps engineer AWS certified Kubernetes Terraform"),
            _doc("alpha.pdf", "Python expert with 5 years backend experience"),
        ]

        result = reciprocal_rank_fusion([list_a, list_b])
        sources = {doc.metadata["source"] for doc in result}

        assert sources == {"alpha.pdf", "beta.pdf", "gamma.pdf"}

    def test_document_in_both_lists_ranks_first(self) -> None:
        """A document appearing in both lists must outrank documents in only one list."""
        shared = _doc("shared.pdf", "Python AWS Docker Kubernetes microservices senior")
        unique_a = _doc("only_a.pdf", "Java Spring Boot Maven enterprise developer")
        unique_b = _doc("only_b.pdf", "C++ embedded systems firmware real-time RTOS")

        list_a = [shared, unique_a]
        list_b = [shared, unique_b]

        result = reciprocal_rank_fusion([list_a, list_b])

        assert result[0].metadata["source"] == "shared.pdf"

    def test_empty_input_lists_return_empty(self) -> None:
        """Two empty lists must produce an empty result."""
        result = reciprocal_rank_fusion([[], []])
        assert result == []

    def test_single_empty_list_returns_empty(self) -> None:
        """A single empty list must produce an empty result."""
        result = reciprocal_rank_fusion([[]])
        assert result == []

    def test_single_list_preserves_rank_order(self) -> None:
        """With a single input list, RRF must preserve the original order."""
        docs = [
            _doc("first.pdf", "First ranked candidate content — Python expert"),
            _doc("second.pdf", "Second ranked candidate content — Java expert"),
            _doc("third.pdf", "Third ranked candidate content — DevOps expert"),
        ]

        result = reciprocal_rank_fusion([docs])
        output_sources = [doc.metadata["source"] for doc in result]

        assert output_sources == ["first.pdf", "second.pdf", "third.pdf"]

    def test_deduplication_across_repeated_references(self) -> None:
        """The same document referenced multiple times must appear only once."""
        content = "Deduplicated candidate: Python AWS Docker senior engineer"
        doc = _doc("dup.pdf", content)

        result = reciprocal_rank_fusion([[doc, doc], [doc]])
        dup_count = sum(1 for d in result if d.metadata["source"] == "dup.pdf")

        assert dup_count == 1

    def test_top_ranked_document_has_highest_score(self) -> None:
        """The document ranked first in all lists must be at position 0 in output."""
        best = _doc("best.pdf", "Best candidate: full-stack Python React AWS certified lead")
        others = [
            _doc(f"cv_{i}.pdf", f"Candidate {i} with partial skill match")
            for i in range(4)
        ]

        list_a = [best] + others[:2]
        list_b = [best] + others[2:]

        result = reciprocal_rank_fusion([list_a, list_b])

        assert result[0].metadata["source"] == "best.pdf"

    def test_result_length_equals_unique_document_count(self) -> None:
        """Result list length must equal the number of unique documents across all lists."""
        list_a = [
            _doc("a.pdf", "Candidate A Python backend"), _doc("b.pdf", "Candidate B DevOps")
        ]
        list_b = [
            _doc("b.pdf", "Candidate B DevOps"), _doc("c.pdf", "Candidate C frontend React")
        ]

        result = reciprocal_rank_fusion([list_a, list_b])

        assert len(result) == 3  # a, b, c


# ─── TestHybridSearch ──────────────────────────────────────────────────────────


class TestHybridSearch:
    """Tests for the main hybrid_search entry point."""

    def test_raises_value_error_when_database_is_empty(self) -> None:
        """hybrid_search must raise ValueError if ChromaDB has zero documents."""
        with patch("src.retrieval.get_document_count", return_value=0):
            with pytest.raises(ValueError, match="database is empty"):
                hybrid_search("Senior Python developer with AWS experience", k=5)

    def test_calls_both_search_methods(self) -> None:
        """hybrid_search must invoke both semantic_search and bm25_search."""
        fake_docs = [_doc(f"cv_{i}.pdf", f"Candidate {i} content with skills") for i in range(3)]

        with (
            patch("src.retrieval.get_document_count", return_value=10),
            patch("src.retrieval.semantic_search", return_value=fake_docs) as mock_semantic,
            patch("src.retrieval.bm25_search", return_value=fake_docs) as mock_bm25,
        ):
            result = hybrid_search("Python developer with 5 years experience", k=3)

            mock_semantic.assert_called_once()
            mock_bm25.assert_called_once()
            assert isinstance(result, list)

    def test_returns_at_most_k_results(self) -> None:
        """hybrid_search must return no more than k documents."""
        fake_docs = [
            _doc(f"cv_{i}.pdf", f"Candidate {i} with detailed experience and skills set")
            for i in range(10)
        ]

        with (
            patch("src.retrieval.get_document_count", return_value=50),
            patch("src.retrieval.semantic_search", return_value=fake_docs),
            patch("src.retrieval.bm25_search", return_value=fake_docs),
        ):
            result = hybrid_search("Full-stack engineer React Node.js", k=3)

        assert len(result) <= 3

    def test_returns_list_of_documents(self) -> None:
        """hybrid_search must return a list of Document objects."""
        fake_docs = [
            _doc("cv_test.pdf", "Test candidate content with Python and AWS skills listed")
        ]

        with (
            patch("src.retrieval.get_document_count", return_value=5),
            patch("src.retrieval.semantic_search", return_value=fake_docs),
            patch("src.retrieval.bm25_search", return_value=fake_docs),
        ):
            result = hybrid_search("Python backend with cloud experience", k=5)

        assert isinstance(result, list)
        assert all(isinstance(doc, Document) for doc in result)
