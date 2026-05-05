"""
Module 2 – ChromaDB Vector Storage.

Manages the embedding and persistence of CV document chunks into a local
ChromaDB collection. Provides a clean interface for storing, querying,
and managing the vector store lifecycle — including duplicate prevention
via source-file metadata filtering.

Typical usage::

    from src.storage import store_documents, get_vectorstore

    store_documents(my_document_chunks)
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search("Python developer", k=5)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from src.utils import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    get_logger,
)

logger = get_logger(__name__)


# ─── Embedding Provider ─────────────────────────────────────────────────────────


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Initialise the shared HuggingFace sentence-transformer embedding model.

    Normalised embeddings are enabled to ensure cosine similarity scores
    are correctly bounded in [0, 1].

    Returns:
        A :class:`HuggingFaceEmbeddings` instance ready for encoding.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ─── Vector Store Lifecycle ─────────────────────────────────────────────────────


def get_vectorstore(persist_dir: Optional[Path] = None) -> Chroma:
    """
    Connect to (or create) the persistent local ChromaDB vector store.

    If the collection does not yet exist, ChromaDB creates it automatically.
    The returned object exposes the full LangChain VectorStore interface,
    enabling both direct similarity searches and LangChain retriever chains.

    Args:
        persist_dir: Filesystem directory where ChromaDB persists its data.
            Defaults to :data:`~src.utils.CHROMA_DIR`.

    Returns:
        A :class:`~langchain_community.vectorstores.Chroma` instance connected
        to the configured collection.
    """
    if persist_dir is None:
        persist_dir = CHROMA_DIR
    persist_dir = Path(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    logger.debug(
        "Connected to ChromaDB collection '%s' at '%s'.",
        COLLECTION_NAME,
        persist_dir,
    )
    return vectorstore


def store_documents(
    documents: List[Document],
    persist_dir: Optional[Path] = None,
) -> None:
    """
    Embed and upsert a list of Document chunks into the ChromaDB collection.

    Documents are embedded using the configured HuggingFace model and written
    to the persistent local ChromaDB store. This operation is append-only;
    existing entries are not overwritten.

    Args:
        documents: Chunked :class:`~langchain.schema.Document` objects to store.
            Each document should carry ``source`` metadata for deduplication.
        persist_dir: Override for the ChromaDB persistence directory.

    Raises:
        ValueError: If ``documents`` is an empty list.
        RuntimeError: If the ChromaDB ``add_documents`` call fails unexpectedly.
    """
    if not documents:
        raise ValueError(
            "No documents provided for storage. "
            "Ensure PDF ingestion completed before calling store_documents()."
        )

    logger.info("Embedding and storing %d document chunks...", len(documents))
    vectorstore = get_vectorstore(persist_dir)

    try:
        vectorstore.add_documents(documents)
        logger.info(
            "Successfully stored %d chunks into collection '%s'.",
            len(documents),
            COLLECTION_NAME,
        )
    except Exception as exc:
        raise RuntimeError(
            f"ChromaDB add_documents failed: {exc}. "
            "Check that the ChromaDB process is not locked by another instance."
        ) from exc


def get_all_sources(persist_dir: Optional[Path] = None) -> List[str]:
    """
    Retrieve a sorted, deduplicated list of all source PDF filenames in ChromaDB.

    Used by the ingestion pipeline to identify files that have already been
    indexed, preventing duplicate vector entries.

    Args:
        persist_dir: Override for the ChromaDB persistence directory.

    Returns:
        A sorted :class:`list` of unique source filenames presently stored.
        Returns an empty list if the collection is empty or on database error.
    """
    try:
        vectorstore = get_vectorstore(persist_dir)
        collection = vectorstore._collection
        results = collection.get(include=["metadatas"])
        sources = {
            meta.get("source", "")
            for meta in results.get("metadatas", [])
            if meta.get("source")
        }
        return sorted(sources)
    except Exception as exc:
        logger.warning("Could not retrieve existing sources from ChromaDB: %s", exc)
        return []


def get_document_count(persist_dir: Optional[Path] = None) -> int:
    """
    Return the total number of document chunks stored in the ChromaDB collection.

    Args:
        persist_dir: Override for the ChromaDB persistence directory.

    Returns:
        Integer count of stored chunks, or 0 if the collection is inaccessible.
    """
    try:
        vectorstore = get_vectorstore(persist_dir)
        return vectorstore._collection.count()
    except Exception as exc:
        logger.warning("Could not count documents in ChromaDB: %s", exc)
        return 0


def reset_collection(persist_dir: Optional[Path] = None) -> None:
    """
    Permanently delete and recreate the ChromaDB collection.

    .. warning::
        This is a **destructive operation** that removes all stored vectors
        and metadata. Use only when a full re-ingestion is intended.

    Args:
        persist_dir: Override for the ChromaDB persistence directory.
    """
    vectorstore = get_vectorstore(persist_dir)
    vectorstore._client.delete_collection(COLLECTION_NAME)
    logger.warning(
        "ChromaDB collection '%s' has been deleted. "
        "It will be recreated automatically on the next write.",
        COLLECTION_NAME,
    )
