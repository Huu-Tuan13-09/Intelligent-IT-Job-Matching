# ─────────────────────────────────────────────────────────────────────────────
# Intelligent IT Job Matching RAG System – Dockerfile
# Base: python:3.10-slim | Optimised layers | Model pre-baked into image
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.10-slim

# ── Environment Variables ──────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Bake HuggingFace model cache inside the image at a known, fixed path
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence_transformers \
    # Suppress Streamlit telemetry & interactive prompts
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

WORKDIR /app

# ── Layer 1: System Dependencies ───────────────────────────────────────────────
# Required by:
#   - pdfplumber / pypdfium2  → libglib2.0-0
#   - PyMuPDF (fitz)          → libgomp1 (OpenMP runtime)
#   - Health-check probe      → curl
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libglib2.0-0 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Non-root User (created early so we can chown later) ────────────────────────
RUN useradd --create-home --uid 1000 appuser

# ── Layer 2: Python Dependencies (cached unless requirements.txt changes) ───────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Layer 3: Embedding Model Warm-up ───────────────────────────────────────────
# Downloads all-MiniLM-L6-v2 (~90 MB) into the image during build time.
# This means the container starts instantly — no runtime download required.
RUN mkdir -p /app/.cache && \
    python - <<'EOF'
from sentence_transformers import SentenceTransformer
print(">>> Downloading embedding model: all-MiniLM-L6-v2 ...")
model = SentenceTransformer("all-MiniLM-L6-v2")
# Run one test encode to ensure all tokenizer files are also cached
_ = model.encode(["Warm-up test sentence for IT Job Matching RAG System."])
print(">>> Model download complete. Cache baked into image.")
EOF

# Fix ownership of the cached model files so appuser can access them
RUN chown -R appuser:appuser /app/.cache

# ── Layer 4: Application Source Code ───────────────────────────────────────────
COPY --chown=appuser:appuser . .

# ── Layer 5: Data Directories ──────────────────────────────────────────────────
# Pre-create mount-point directories with correct ownership.
# When docker-compose mounts ./data → /app/data, the container already owns them.
RUN mkdir -p /app/data/raw_cvs /app/data/chroma_db \
    && chown -R appuser:appuser /app/data

# ── Switch to Non-root User ────────────────────────────────────────────────────
USER appuser

# ── Expose Streamlit Port ─────────────────────────────────────────────────────
EXPOSE 8501

# ── Health Check ──────────────────────────────────────────────────────────────
# start_period: generous window for first model load from cache
HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=90s \
    --retries=3 \
    CMD curl --silent --fail http://localhost:8501/_stcore/health || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0"]
