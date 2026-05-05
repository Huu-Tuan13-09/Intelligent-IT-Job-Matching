"""
Module 3 – Hybrid CV Retrieval Pipeline.

Implements a two-pronged retrieval strategy to maximise recall for both
semantic intent and exact keyword matches — critical in technical recruiting
where specific terms like "Kubernetes", "AWS Lambda", or "PyTorch" must not
be missed by pure vector similarity.

Strategy:
    1. **Semantic Search** – ChromaDB cosine similarity (catches conceptual matches).
    2. **BM25 Keyword Search** – in-memory rank_bm25 index (catches exact tech terms).
    3. **Reciprocal Rank Fusion (RRF)** – merges and re-ranks results from both methods.

Reference:
    Cormack, G.V., Clarke, C.L.A., Buettcher, S. (2009).
    "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods."
    ACM SIGIR 2009.

Typical usage::

    from src.retrieval import hybrid_search

    results = hybrid_search("Senior Python backend engineer with AWS experience", k=5)
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.storage import get_document_count, get_vectorstore
from src.utils import TOP_K_RESULTS, get_logger

logger = get_logger(__name__)

# ─── RRF Hyper-parameter ───────────────────────────────────────────────────────
# Standard constant k=60 from the original RRF paper.
# Increasing this reduces the influence of top-ranked results;
# decreasing it amplifies the advantage of highly-ranked documents.
_RRF_K: int = 60


# ─── Text Utilities ────────────────────────────────────────────────────────────


def _tokenize(text: str) -> List[str]:
    """
    Tokenise a string into lowercase alphanumeric tokens for BM25 indexing.

    Uses regex word-boundary splitting to handle technical terms correctly,
    e.g. "C++" → ["c"], "node.js" → ["node", "js"], "AWS_Lambda" → ["aws", "lambda"].

    Args:
        text: Raw input string.

    Returns:
        A list of lowercase tokens extracted from the input.
    """
    return re.findall(r"\b\w+\b", text.lower())


# ─── Semantic Search ───────────────────────────────────────────────────────────


def semantic_search(
    jd_text: str,
    k: int = TOP_K_RESULTS,
) -> List[Document]:
    """
    Retrieve the top-k CV chunks most semantically similar to the Job Description.

    Uses ChromaDB's cosine similarity over HuggingFace embeddings to surface
    candidates whose overall experience and background align with the JD.

    Args:
        jd_text: The Job Description text used as a query.
        k: Maximum number of results to retrieve.

    Returns:
        A list of :class:`~langchain.schema.Document` objects ordered by
        descending semantic similarity.
    """
    vectorstore = get_vectorstore()
    results: List[Document] = vectorstore.similarity_search(jd_text, k=k)
    logger.debug("Semantic search returned %d results.", len(results))
    return results


# ─── BM25 Keyword Search ───────────────────────────────────────────────────────


def _load_all_chunks_from_db() -> List[Document]:
    """
    Load every stored document chunk from ChromaDB for BM25 corpus construction.

    Returns:
        A list of all :class:`~langchain.schema.Document` objects in the collection.
    """
    vectorstore = get_vectorstore()
    collection = vectorstore._collection
    raw = collection.get(include=["documents", "metadatas"])

    chunks: List[Document] = []
    for content, metadata in zip(
        raw.get("documents", []),
        raw.get("metadatas", []),
    ):
        chunks.append(
            Document(
                page_content=content or "",
                metadata=metadata or {},
            )
        )
    return chunks


def bm25_search(
    jd_text: str,
    k: int = TOP_K_RESULTS,
) -> List[Document]:
    """
    Retrieve top-k CV chunks using BM25 term-frequency / inverse-document-frequency scoring.

    Builds a fresh in-memory BM25Okapi index over all stored chunks on each call,
    then scores each chunk against the tokenised JD query. This approach ensures
    technical keywords (e.g. "Docker", "Terraform", "FastAPI") are weighted heavily
    even when semantically synonymous terms exist.

    Args:
        jd_text: The Job Description text used as a query.
        k: Maximum number of results to retrieve.

    Returns:
        A list of :class:`~langchain.schema.Document` objects ordered by descending BM25 score.
    """
    all_chunks = _load_all_chunks_from_db()
    if not all_chunks:
        logger.warning("No chunks found in ChromaDB for BM25 indexing.")
        return []

    tokenized_corpus = [_tokenize(doc.page_content) for doc in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = _tokenize(jd_text)
    scores = bm25.get_scores(query_tokens)

    scored = sorted(zip(scores, all_chunks), key=lambda x: x[0], reverse=True)
    top_k = [doc for _, doc in scored[:k]]

    logger.debug("BM25 search returned %d results.", len(top_k))
    return top_k


# ─── Reciprocal Rank Fusion ────────────────────────────────────────────────────


def reciprocal_rank_fusion(
    results_lists: List[List[Document]],
    k: int = _RRF_K,
) -> List[Document]:
    """
    Merge multiple ranked document lists using Reciprocal Rank Fusion (RRF).

    Assigns each document a contribution of ``1 / (k + rank)`` per ranked list
    it appears in, accumulates scores across all lists, and re-ranks by the
    aggregate score. Documents appearing in multiple lists and at high positions
    receive the strongest combined signal.

    Document identity is determined by a fingerprint combining the source filename
    and the first 200 characters of content, which handles near-duplicate chunks
    from the same CV sharing slightly different excerpts.

    Args:
        results_lists: A list of already-ranked Document lists (e.g. from
            semantic and BM25 search).
        k: The RRF ranking constant (default 60 per the original paper).

    Returns:
        A deduplicated list of Documents sorted by descending RRF score.
    """
    rrf_scores: Dict[str, float] = defaultdict(float)
    doc_registry: Dict[str, Document] = {}

    for ranked_list in results_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            fingerprint = (
                doc.metadata.get("source", "unknown")
                + "|"
                + doc.page_content[:200]
            )
            rrf_scores[fingerprint] += 1.0 / (k + rank)
            doc_registry[fingerprint] = doc

    sorted_ids = sorted(
        doc_registry.keys(),
        key=lambda fid: rrf_scores[fid],
        reverse=True,
    )
    return [doc_registry[fid] for fid in sorted_ids]


# ─── Hybrid Search Entry Point ─────────────────────────────────────────────────


def hybrid_search(
    jd_text: str,
    k: int = TOP_K_RESULTS,
) -> List[Document]:
    """
    Execute a Hybrid Search combining semantic and BM25 retrieval, fused via RRF.

    This is the primary retrieval entry point consumed by the Generation module.
    Each underlying search fetches ``2×k`` candidates to provide sufficient
    overlap for RRF to work effectively, and the final result is trimmed to ``k``.

    Args:
        jd_text: The Job Description text to match against stored CV chunks.
        k: The final number of top results to return after fusion.

    Returns:
        A list of the ``k`` most relevant :class:`~langchain.schema.Document`
        chunks, ranked by combined semantic + keyword relevance.

    Raises:
        ValueError: If the ChromaDB collection is empty (no CVs ingested yet).
    """
    total_docs = get_document_count()
    if total_docs == 0:
        raise ValueError(
            "The CV database is empty. Please ingest CV documents before searching."
        )

    fetch_k = min(k * 2, total_docs)

    logger.info(
        "Hybrid search started | fetch_k=%d | final_k=%d | total_docs=%d",
        fetch_k,
        k,
        total_docs,
    )

    semantic_results = semantic_search(jd_text, k=fetch_k)
    bm25_results = bm25_search(jd_text, k=fetch_k)

    fused = reciprocal_rank_fusion([semantic_results, bm25_results])
    final = fused[:k]

    logger.info("Hybrid search complete. Returning %d results.", len(final))
    return final
