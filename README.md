# 🎯 Intelligent IT Job Matching RAG System

An end-to-end **Retrieval-Augmented Generation (RAG)** system that automates IT candidate screening. Upload PDF CVs, paste a Job Description, and let the AI surface your best-fit candidates with a detailed evaluation report.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Semantic Chunking** | LangChain `SemanticChunker` preserves logical CV sections (skills, experience, education) |
| **Hybrid Search** | Combines ChromaDB vector similarity + BM25 keyword search via Reciprocal Rank Fusion (RRF) |
| **Local Vector DB** | ChromaDB persisted entirely on-disk — no cloud dependencies |
| **LLM Evaluation** | Groq-hosted `llama-3.3-70b-versatile` generates structured candidate reports |
| **Streamlit UI** | Dark-mode web interface with drag-and-drop CV upload and tabbed results |
| **Duplicate Prevention** | Re-ingesting the same CV is safely skipped |
| **Error Resilience** | Corrupt/unreadable PDFs are logged and skipped without halting the pipeline |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (app.py)                     │
└───────────┬───────────────────────────────┬─────────────────────┘
            │ Upload & Ingest               │ Search & Generate
            ▼                               ▼
┌───────────────────────┐       ┌───────────────────────────────┐
│  Module 1: Ingestion  │       │   Module 3: Hybrid Retrieval  │
│  ─────────────────    │       │   ─────────────────────────── │
│  pdfplumber (primary) │       │   Semantic Search (ChromaDB)  │
│  PyMuPDF (fallback)   │       │   BM25 Keyword Search         │
│  SemanticChunker      │       │   RRF Fusion & Re-ranking     │
└──────────┬────────────┘       └──────────────┬────────────────┘
           │ Chunked Documents                  │ Ranked Docs
           ▼                                    ▼
┌───────────────────────┐       ┌───────────────────────────────┐
│  Module 2: Storage    │       │   Module 4: Generation        │
│  ─────────────────    │       │   ─────────────────────────── │
│  HuggingFace Embed.   │       │   Groq LLM (llama-3.3-70b)    │
│  ChromaDB (local)     │       │   Structured JSON Report      │
│  + Metadata indexing  │       │   Matching Score + Reasoning  │
└───────────────────────┘       └───────────────────────────────┘
```

---

## 📂 Project Structure

```
INTELLIGENT IT JOB MATCHING RAG SYSTEM/
│
├── src/
│   ├── __init__.py
│   ├── utils.py          # Logging, config, constants
│   ├── ingestion.py      # Module 1 – PDF parsing & semantic chunking
│   ├── storage.py        # Module 2 – ChromaDB vector store
│   ├── retrieval.py      # Module 3 – Hybrid search (semantic + BM25 + RRF)
│   └── generation.py     # Module 4 – LLM evaluation report
│
├── data/
│   ├── raw_cvs/          # ← Drop your PDF CVs here
│   └── chroma_db/        # Auto-created: persisted vector database
│
├── tests/
│   ├── test_ingestion.py
│   ├── test_storage.py
│   └── test_retrieval.py
│
├── app.py                # Streamlit web application entry point
├── Dockerfile            # Container image definition
├── docker-compose.yml    # Orchestration: ports, volumes, env
├── .dockerignore         # Build-context exclusions
├── .env                  # Your API keys (DO NOT commit)
├── .env.example          # Template — copy to .env
├── requirements.txt
└── README.md
```

---

## ⚙️ Prerequisites

- **Python 3.10+** (check with `python --version`)
- **pip** package manager
- A **free Groq API key** → [https://console.groq.com](https://console.groq.com)

> **Note on PyTorch:** `sentence-transformers` requires PyTorch. The default `pip install` fetches the CPU-only build which is ~200 MB. This is a one-time download.

---

## 🚀 Installation

### 1. Clone / navigate to the project

```bash
cd "INTELLIGENT IT JOB MATCHING RAG SYSTEM"
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> ⏳ First install downloads the `sentence-transformers` model (~90 MB) and PyTorch. This takes 2–5 minutes; subsequent runs are instant.

---

## 🔑 Configuration

### 4. Set up your `.env` file

Copy the template and fill in your Groq API key:

```bash
copy .env.example .env      # Windows
cp .env.example .env        # macOS/Linux
```

Open `.env` and replace the placeholder:

```env
GROQ_API_KEY=gsk_your_actual_key_here   # ← from console.groq.com (free)
EMBEDDING_MODEL=all-MiniLM-L6-v2        # Keep as-is for English CVs
CHROMA_PERSIST_DIR=data/chroma_db
COLLECTION_NAME=cv_collection
TOP_K_RESULTS=5                         # Candidates returned per query
LOG_LEVEL=INFO
```

---

## ▶️ Running the Application

### 5. Launch Streamlit

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

## 🐳 Docker Deployment (Recommended)

Docker bundles the entire stack — Python, system libraries, and the embedding model — into a self-contained image. No local Python setup required.

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- Groq API key configured in `.env`

### Step 1 — Configure `.env`

```bash
copy .env.example .env   # Windows
cp .env.example .env     # macOS / Linux
```

Open `.env` and set your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_key_here
```

### Step 2 — Build the Image

```bash
docker compose build
```

> ⏳ First build takes **5–10 minutes** (downloads PyTorch + pre-bakes the `all-MiniLM-L6-v2` model into the image). Subsequent builds use the cached layers and complete in seconds.

### Step 3 — Start the Application

```bash
docker compose up
```

Open **http://localhost:8501** in your browser.

To run in detached (background) mode:
```bash
docker compose up -d
```

### Step 4 — Stop the Application

```bash
docker compose down
```

> 💾 All CVs and the ChromaDB index are stored in `./data/` on your host machine. They persist across container restarts and rebuilds.

### Useful Docker Commands

| Command | Purpose |
|---|---|
| `docker compose build` | Build / rebuild the image |
| `docker compose up -d` | Start in background |
| `docker compose down` | Stop and remove containers |
| `docker compose logs -f` | Stream live container logs |
| `docker compose ps` | Check container status |
| `docker exec -it it-job-matcher bash` | Open a shell inside the container |

---

## 📋 Usage Workflow

### Step 1 — Upload CVs
- In the **sidebar**, click the upload area and select one or more PDF CV files.
- Files are saved to `data/raw_cvs/` automatically.

### Step 2 — Ingest CVs
- Click **🚀 Ingest CVs** in the sidebar.
- The system extracts text, creates semantic chunks, embeds them, and stores them in ChromaDB.
- The **Database Status** panel shows chunk and CV counts.

> **Tip:** You can add more CVs at any time without re-ingesting existing ones.

### Step 3 — Search with a Job Description
- Paste a full Job Description into the text area.
- Click **🔍 Find Matching Candidates**.
- The system runs hybrid search and sends results to the Groq LLM.

### Step 4 — Review Reports
- Results appear as tabs, one per candidate, sorted by **Matching Score**.
- Each tab shows:
  - 📊 **Matching Score** (0–100)
  - 📋 **Assessment Summary**
  - 💪 **Key Strengths** (evidence-backed from CV)
  - 🔍 **Skill Gaps** (required by JD but absent from CV)

---

## 🧪 Running Unit Tests

```bash
pytest tests/ -v --tb=short
```

Expected output:
```
tests/test_ingestion.py::TestLoadPdf::test_valid_pdf_returns_non_empty_string  PASSED
tests/test_ingestion.py::TestChunkDocuments::test_returns_list_of_documents    PASSED
...
tests/test_storage.py::TestStoreDocuments::...                                 PASSED
tests/test_retrieval.py::TestReciprocalRankFusion::...                         PASSED
========================= N passed in Xs =========================
```

---

## ➕ Adding CVs Without Restarting

Simply drop additional PDF files into `data/raw_cvs/` and click **🚀 Ingest CVs** again. Already-indexed files are automatically skipped — only new CVs are processed.

---

## 🔧 Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Groq API key for LLM inference |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace sentence-transformer model |
| `CHROMA_PERSIST_DIR` | `data/chroma_db` | ChromaDB storage directory (relative to project root) |
| `COLLECTION_NAME` | `cv_collection` | ChromaDB collection name |
| `TOP_K_RESULTS` | `5` | Maximum candidates returned per JD query |
| `LOG_LEVEL` | `INFO` | Logging verbosity: `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## 🛠️ Troubleshooting

### "GROQ_API_KEY is not configured"
→ Open `.env` and replace `your_groq_api_key_here` with your actual key from [console.groq.com](https://console.groq.com).

### "Could not extract any text from '...' "
→ The PDF may be a **scanned image** (no selectable text). Use an OCR tool like Adobe Acrobat or `ocrmypdf` to add text layer first.

### ChromaDB lock error
→ Only one instance of the app can access ChromaDB at a time. Close other Streamlit tabs or processes and restart.

### Slow first ingestion
→ The HuggingFace embedding model is downloaded on first use (~90 MB). Subsequent runs load from local cache (usually `~/.cache/huggingface`).

### Docker: Permission denied writing to `data/`
→ On Linux hosts, the `./data` directory on the host may be owned by `root`. Fix with:
```bash
sudo chown -R 1000:1000 ./data
```

### Docker: Image build fails at model download step
→ This requires internet access during build. Ensure Docker has outbound connectivity. If behind a proxy, configure Docker's proxy settings in Docker Desktop → Settings → Resources → Proxies.

### Docker: Port 8501 already in use
→ Another process is using port 8501. Either stop it, or change the host port in `docker-compose.yml`:
```yaml
ports:
  - "8502:8501"   # Use 8502 on the host instead
```

---

## 📄 License

MIT License — free to use, modify, and distribute.
