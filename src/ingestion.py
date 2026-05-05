"""
Module 1 – CV Ingestion Pipeline.

Handles PDF text extraction and semantic chunking of CV documents.
Uses pdfplumber as the primary parser with PyMuPDF (fitz) as a fallback,
and applies LangChain's SemanticChunker for coherent, boundary-aware
text splitting that preserves logical CV sections (skills, experience, etc.).

Typical usage::

    from pathlib import Path
    from src.ingestion import ingest_all_cvs

    documents = ingest_all_cvs(Path("data/raw_cvs"))
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
import pdfplumber
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

from src.utils import EMBEDDING_MODEL, RAW_CVS_DIR, get_logger

logger = get_logger(__name__)

# Minimum character count for a chunk to be considered valid.
_MIN_CHUNK_LENGTH: int = 50

# Percentile threshold for SemanticChunker breakpoints.
# Higher values = fewer, larger chunks; lower values = more, smaller chunks.
_BREAKPOINT_THRESHOLD: int = 85


# ─── PDF Text Extraction ───────────────────────────────────────────────────────


def _extract_with_pdfplumber(file_path: Path) -> Optional[str]:
    """
    Attempt to extract text from a PDF using pdfplumber.

    Args:
        file_path: Path to the target PDF file.

    Returns:
        Extracted text string, or ``None`` if extraction fails or yields empty text.
    """
    try:
        with pdfplumber.open(file_path) as pdf:
            pages_text = [page.extract_text() or "" for page in pdf.pages]
        full_text = "\n".join(pages_text).strip()
        return full_text if full_text else None
    except Exception as exc:
        logger.warning(
            "pdfplumber failed for '%s': %s. Trying PyMuPDF fallback.",
            file_path.name,
            exc,
        )
        return None


def _extract_with_pymupdf(file_path: Path) -> Optional[str]:
    """
    Attempt to extract text from a PDF using PyMuPDF (fitz) as a fallback.

    Args:
        file_path: Path to the target PDF file.

    Returns:
        Extracted text string, or ``None`` if extraction fails.
    """
    try:
        doc = fitz.open(str(file_path))
        pages_text: List[str] = [page.get_text("text") for page in doc]
        doc.close()
        full_text = "\n".join(pages_text).strip()
        return full_text if full_text else None
    except Exception as exc:
        logger.error(
            "PyMuPDF also failed for '%s': %s. File will be skipped.",
            file_path.name,
            exc,
        )
        return None


def load_pdf(file_path: Path) -> str:
    """
    Extract raw plain text from a PDF using a two-layer parsing strategy.

    Attempts pdfplumber first (preferred for structured text); falls back to
    PyMuPDF if the primary parser returns empty text or raises an error.

    Args:
        file_path: Path to the target PDF file.

    Returns:
        Extracted plain text from the entire PDF document.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If both parsers fail to extract any readable text
            (e.g. scanned image-only PDFs or severely corrupted files).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: '{file_path}'")

    logger.info("Extracting text from: %s", file_path.name)

    text = _extract_with_pdfplumber(file_path)
    if text:
        logger.debug(
            "pdfplumber succeeded for '%s' (%d chars).", file_path.name, len(text)
        )
        return text

    text = _extract_with_pymupdf(file_path)
    if text:
        logger.debug(
            "PyMuPDF fallback succeeded for '%s' (%d chars).", file_path.name, len(text)
        )
        return text

    raise ValueError(
        f"Could not extract any text from '{file_path.name}'. "
        "The file may be scanned/image-based, password-protected, or corrupted."
    )


# ─── Semantic Chunking ─────────────────────────────────────────────────────────


def _get_semantic_chunker() -> SemanticChunker:
    """
    Initialise a SemanticChunker backed by the configured HuggingFace embedding model.

    The chunker splits text at points where the embedding similarity between
    consecutive sentences drops below a percentile threshold, ensuring that
    logically coherent CV sections (skills, work history, education) are
    preserved within single chunks.

    Returns:
        A configured :class:`SemanticChunker` instance.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=_BREAKPOINT_THRESHOLD,
    )


def chunk_documents(
    raw_text: str,
    source_name: str,
    page_count: int = 0,
) -> List[Document]:
    """
    Split raw CV text into semantically coherent chunks with provenance metadata.

    Each resulting :class:`~langchain.schema.Document` carries metadata fields
    that allow the downstream retrieval module to identify and cite its source:

    - ``source``: original PDF filename
    - ``chunk_index``: 0-based position within the document
    - ``chunk_length``: character count of the chunk's content
    - ``page_count``: number of pages in the original PDF
    - ``total_chunks``: total number of chunks produced from this document

    Args:
        raw_text: Full plain-text content extracted from the CV PDF.
        source_name: Filename of the original PDF (used as provenance metadata).
        page_count: Number of pages in the source PDF (informational metadata).

    Returns:
        A list of :class:`~langchain.schema.Document` objects with enriched metadata.

    Raises:
        ValueError: If ``raw_text`` is empty or contains only whitespace.
    """
    if not raw_text.strip():
        raise ValueError(
            f"Cannot chunk empty text from source '{source_name}'. "
            "Ensure the PDF was parsed correctly before chunking."
        )

    chunker = _get_semantic_chunker()
    raw_chunks: List[Document] = chunker.create_documents([raw_text])

    # Attach rich provenance metadata to every chunk
    enriched: List[Document] = []
    for idx, chunk in enumerate(raw_chunks):
        # Skip chunks that are too short to be meaningful
        if len(chunk.page_content.strip()) < _MIN_CHUNK_LENGTH:
            logger.debug(
                "Skipping short chunk %d from '%s' (%d chars).",
                idx,
                source_name,
                len(chunk.page_content),
            )
            continue
        enriched.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    "source": source_name,
                    "chunk_index": idx,
                    "chunk_length": len(chunk.page_content),
                    "page_count": page_count,
                    "total_chunks": len(raw_chunks),
                },
            )
        )

    logger.info(
        "Chunked '%s' → %d semantic chunks (from %d raw).",
        source_name,
        len(enriched),
        len(raw_chunks),
    )
    return enriched


# ─── Batch Ingestion ───────────────────────────────────────────────────────────


def ingest_all_cvs(
    cv_dir: Optional[Path] = None,
    skip_sources: Optional[List[str]] = None,
) -> List[Document]:
    """
    Batch-process all PDF files in a directory into chunked LangChain Documents.

    Iterates over every ``.pdf`` file in ``cv_dir``, extracts text using the
    dual-parser strategy, applies semantic chunking, and collects all resulting
    Document chunks into a flat list for downstream storage.

    Files listed in ``skip_sources`` are silently skipped, enabling incremental
    ingestion without re-processing already-indexed CVs.

    Args:
        cv_dir: Directory containing PDF CV files.
            Defaults to :data:`~src.utils.RAW_CVS_DIR`.
        skip_sources: Filenames of CVs already present in the vector store.
            These files will be skipped to prevent duplicate entries.

    Returns:
        A flat :class:`list` of all Document chunks from all successfully
        processed PDFs. Returns an empty list if no PDFs are found.
    """
    if cv_dir is None:
        cv_dir = RAW_CVS_DIR
    cv_dir = Path(cv_dir)

    if not cv_dir.exists():
        logger.warning("CV directory '%s' does not exist. Creating it.", cv_dir)
        cv_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(cv_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in '%s'.", cv_dir)
        return []

    skip_sources = skip_sources or []
    all_documents: List[Document] = []
    success_count = 0
    skipped_count = 0
    error_count = 0

    for pdf_path in pdf_files:
        if pdf_path.name in skip_sources:
            logger.info("Skipping already-ingested file: %s", pdf_path.name)
            skipped_count += 1
            continue

        # Retrieve page count before full extraction (best-effort)
        page_count = 0
        try:
            with pdfplumber.open(pdf_path) as pdf:
                page_count = len(pdf.pages)
        except Exception:
            pass  # Non-critical; page_count remains 0

        try:
            raw_text = load_pdf(pdf_path)
            chunks = chunk_documents(raw_text, pdf_path.name, page_count)
            all_documents.extend(chunks)
            success_count += 1
        except (FileNotFoundError, ValueError) as exc:
            logger.error("Skipping '%s' – %s", pdf_path.name, exc)
            error_count += 1
        except Exception as exc:
            logger.error(
                "Unexpected error processing '%s': %s", pdf_path.name, exc
            )
            error_count += 1

    logger.info(
        "Ingestion complete | Processed: %d | Skipped: %d | Errors: %d | "
        "Total chunks: %d",
        success_count,
        skipped_count,
        error_count,
        len(all_documents),
    )
    return all_documents
