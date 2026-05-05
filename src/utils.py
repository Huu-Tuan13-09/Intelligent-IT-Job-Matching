"""
Shared utilities for the IT Job Matching RAG System.

Provides centralised logging configuration, environment variable loading
via python-dotenv, and application-wide constants consumed by all modules.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# ─── Load .env file ────────────────────────────────────────────────────────────
_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
_ENV_PATH: Path = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

# ─── Application Constants ─────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "cv_collection")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# Parse TOP_K_RESULTS with safe fallback
try:
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))
except ValueError:
    TOP_K_RESULTS = 5

# Resolved filesystem paths
RAW_CVS_DIR: Path = _PROJECT_ROOT / "data" / "raw_cvs"
CHROMA_DIR: Path = _PROJECT_ROOT / CHROMA_PERSIST_DIR


# ─── Logger Factory ────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """
    Create and configure a named logger with a consistent output format.

    Loggers are idempotent — calling this function multiple times with the
    same name returns the same logger without adding duplicate handlers.

    Args:
        name: Logger name (typically ``__name__`` of the calling module).

    Returns:
        A configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    log_level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    logger.setLevel(log_level)
    logger.propagate = False

    return logger
