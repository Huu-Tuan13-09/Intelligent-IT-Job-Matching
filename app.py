"""
app.py – Streamlit Web Application for the Intelligent IT Job Matching RAG System.

Entry point for the web interface. Provides:
    - Sidebar: CV upload, ingestion controls, database status.
    - Main panel: Job Description input and candidate search.
    - Results panel: tabbed evaluation reports with visual matching scores.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

# ─── Page Configuration (must be first Streamlit call) ────────────────────────
st.set_page_config(
    page_title="IT Job Match AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Google Fonts ─────────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global Reset ─────────────────────────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
        min-height: 100vh;
    }

    /* ── Hero Header ──────────────────────────────────────────────────────── */
    .hero-container {
        background: linear-gradient(135deg, rgba(88, 166, 255, 0.15) 0%, rgba(63, 185, 80, 0.10) 100%);
        border: 1px solid rgba(88, 166, 255, 0.3);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        backdrop-filter: blur(10px);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #58a6ff, #3fb950);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0 0 0.5rem 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #8b949e;
        margin: 0;
    }

    /* ── Score Gauge ──────────────────────────────────────────────────────── */
    .score-container {
        display: flex;
        align-items: center;
        gap: 1.5rem;
        background: rgba(22, 27, 34, 0.8);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        border: 1px solid rgba(48, 54, 61, 0.8);
        margin-bottom: 1.25rem;
    }
    .score-circle {
        width: 72px;
        height: 72px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.4rem;
        font-weight: 800;
        flex-shrink: 0;
        border: 3px solid;
    }
    .score-high   { background: rgba(63, 185, 80, 0.15);  border-color: #3fb950; color: #3fb950; }
    .score-medium { background: rgba(210, 153, 34, 0.15); border-color: #d29922; color: #d29922; }
    .score-low    { background: rgba(248, 81, 73, 0.15);  border-color: #f85149; color: #f85149; }
    .score-info h3 { margin: 0 0 0.2rem 0; font-size: 1.1rem; font-weight: 700; color: #e6edf3; }
    .score-info p  { margin: 0; font-size: 0.85rem; color: #8b949e; }

    /* ── Info Cards ───────────────────────────────────────────────────────── */
    .info-card {
        background: rgba(22, 27, 34, 0.7);
        border: 1px solid rgba(48, 54, 61, 0.9);
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .info-card-title {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #58a6ff;
        margin-bottom: 0.6rem;
    }
    .tag-list { display: flex; flex-wrap: wrap; gap: 0.4rem; }
    .tag-strength {
        background: rgba(63, 185, 80, 0.15);
        color: #3fb950;
        border: 1px solid rgba(63, 185, 80, 0.35);
        border-radius: 20px;
        padding: 0.2rem 0.7rem;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .tag-gap {
        background: rgba(248, 81, 73, 0.12);
        color: #f85149;
        border: 1px solid rgba(248, 81, 73, 0.3);
        border-radius: 20px;
        padding: 0.2rem 0.7rem;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* ── Summary Box ──────────────────────────────────────────────────────── */
    .summary-box {
        background: rgba(88, 166, 255, 0.06);
        border-left: 3px solid #58a6ff;
        border-radius: 0 8px 8px 0;
        padding: 0.85rem 1.1rem;
        margin: 0.75rem 0;
        color: #c9d1d9;
        font-size: 0.92rem;
        line-height: 1.65;
    }

    /* ── Step Badges ──────────────────────────────────────────────────────── */
    .step-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(88, 166, 255, 0.1);
        border: 1px solid rgba(88, 166, 255, 0.3);
        border-radius: 8px;
        padding: 0.4rem 0.85rem;
        font-size: 0.82rem;
        color: #58a6ff;
        font-weight: 500;
        margin-bottom: 0.5rem;
    }

    /* ── Sidebar ──────────────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
        border-right: 1px solid rgba(48, 54, 61, 0.8);
    }
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: #e6edf3;
        font-weight: 700;
    }

    /* ── Streamlit Widget Overrides ───────────────────────────────────────── */
    .stTextArea textarea {
        background: rgba(22, 27, 34, 0.9) !important;
        border: 1px solid rgba(48, 54, 61, 0.9) !important;
        border-radius: 10px !important;
        color: #e6edf3 !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stTextArea textarea:focus {
        border-color: #58a6ff !important;
        box-shadow: 0 0 0 2px rgba(88, 166, 255, 0.15) !important;
    }
    .stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(88, 166, 255, 0.25) !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Inter', sans-serif;
        font-weight: 500;
    }

    /* ── Metric Override ──────────────────────────────────────────────────── */
    [data-testid="metric-container"] {
        background: rgba(22, 27, 34, 0.8);
        border: 1px solid rgba(48, 54, 61, 0.7);
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }

    /* ── Divider ──────────────────────────────────────────────────────────── */
    hr { border-color: rgba(48, 54, 61, 0.7) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Lazy Imports (avoids import errors if dependencies not installed) ─────────
from src.utils import RAW_CVS_DIR  # noqa: E402


# ─── Session State Initialisation ─────────────────────────────────────────────
def _init_session_state() -> None:
    """Initialise all Streamlit session state keys on first load."""
    defaults = {
        "ingestion_done": False,
        "doc_count": 0,
        "ingested_sources": [],
        "search_results": [],
        "reports": [],
        "last_jd": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ─── Score Colour Logic ────────────────────────────────────────────────────────
def _score_class(score: int) -> str:
    if score >= 75:
        return "score-high"
    if score >= 50:
        return "score-medium"
    return "score-low"


def _score_label(score: int) -> str:
    if score >= 75:
        return "Strong Match"
    if score >= 50:
        return "Moderate Match"
    return "Low Match"


# ─── Sidebar ──────────────────────────────────────────────────────────────────
def _render_sidebar() -> None:
    """Render the sidebar with CV upload, ingestion controls, and DB status."""
    with st.sidebar:
        st.markdown("## 🎯 IT Job Match AI")
        st.caption("Powered by RAG + Groq LLM")

        st.markdown("---")

        # ── DB Status ──────────────────────────────────────────────────────────
        st.markdown("### 📊 Database Status")
        try:
            from src.storage import get_document_count, get_all_sources

            count = get_document_count()
            sources = get_all_sources()
            st.session_state.doc_count = count
            st.session_state.ingested_sources = sources
        except Exception:
            count = 0
            sources = []

        col1, col2 = st.columns(2)
        col1.metric("📄 Chunks", count)
        col2.metric("📁 CVs", len(sources))

        if sources:
            with st.expander("📂 Indexed CVs", expanded=False):
                for src in sources:
                    st.markdown(f"✅ `{src}`")

        st.markdown("---")

        # ── CV Upload ─────────────────────────────────────────────────────────
        st.markdown("### ⬆️ Upload CVs")
        uploaded_files = st.file_uploader(
            "Drop PDF files here",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more CV PDF files to add to the database.",
            key="cv_uploader",
        )

        if uploaded_files:
            RAW_CVS_DIR.mkdir(parents=True, exist_ok=True)
            saved = []
            for f in uploaded_files:
                dest = RAW_CVS_DIR / f.name
                with open(dest, "wb") as fp:
                    fp.write(f.read())
                saved.append(f.name)
            st.success(f"✅ {len(saved)} file(s) saved to `data/raw_cvs/`")

        st.markdown("---")

        # ── Ingestion ─────────────────────────────────────────────────────────
        st.markdown("### ⚙️ Indexing")
        ingest_col, reset_col = st.columns(2)

        if ingest_col.button("🚀 Ingest CVs", use_container_width=True, type="primary"):
            _run_ingestion()

        if reset_col.button("🗑️ Reset DB", use_container_width=True):
            _run_reset()

        st.markdown("---")
        st.caption(
            "**How it works:**\n"
            "1. Upload PDF CVs\n"
            "2. Click **Ingest CVs**\n"
            "3. Paste a Job Description\n"
            "4. Click **Find Matches**"
        )


# ─── Ingestion Runner ─────────────────────────────────────────────────────────
def _run_ingestion() -> None:
    """Execute the full ingestion pipeline with progress feedback."""
    from src.ingestion import ingest_all_cvs
    from src.storage import store_documents, get_all_sources, get_document_count

    with st.sidebar:
        with st.spinner("🔍 Reading PDFs and building semantic chunks…"):
            try:
                existing = get_all_sources()
                docs = ingest_all_cvs(cv_dir=RAW_CVS_DIR, skip_sources=existing)

                if not docs:
                    st.warning("⚠️ No new CVs to ingest. Upload PDFs first or check the folder.")
                    return

                st.info(f"📦 Created {len(docs)} chunks. Embedding into ChromaDB…")
                store_documents(docs)

                new_count = get_document_count()
                st.session_state.doc_count = new_count
                st.session_state.ingested_sources = get_all_sources()
                st.session_state.ingestion_done = True
                st.success(f"✅ Done! Database now has {new_count} total chunks.")
                st.rerun()

            except Exception as exc:
                st.error(f"❌ Ingestion failed: {exc}")


def _run_reset() -> None:
    """Reset (wipe) the ChromaDB collection after user confirmation."""
    from src.storage import reset_collection

    try:
        reset_collection()
        st.session_state.ingestion_done = False
        st.session_state.doc_count = 0
        st.session_state.ingested_sources = []
        st.session_state.reports = []
        st.sidebar.success("🗑️ Database cleared successfully.")
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"❌ Reset failed: {exc}")


# ─── Report Card Renderer ─────────────────────────────────────────────────────
def _render_report_card(report: Dict[str, Any]) -> None:
    """Render a single candidate evaluation report as a rich UI card."""
    score = report.get("matching_score", 0)
    name = report.get("candidate_name", "Unknown Candidate")
    source = report.get("source_file", "N/A")
    summary = report.get("summary", "No summary available.")
    strengths: List[str] = report.get("strengths", [])
    gaps: List[str] = report.get("skill_gaps", [])

    css_class = _score_class(score)
    label = _score_label(score)

    # Score header card
    st.markdown(
        f"""
        <div class="score-container">
            <div class="score-circle {css_class}">{score}</div>
            <div class="score-info">
                <h3>{name}</h3>
                <p>📁 {source} &nbsp;|&nbsp; 🏷️ {label}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Score progress bar
    bar_color = (
        "#3fb950" if score >= 75 else "#d29922" if score >= 50 else "#f85149"
    )
    st.markdown(
        f"""
        <div style="background:rgba(48,54,61,0.6);border-radius:6px;height:8px;margin-bottom:1.25rem;overflow:hidden;">
            <div style="width:{score}%;height:100%;background:{bar_color};
                        border-radius:6px;transition:width 0.6s ease;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Summary
    st.markdown(
        f'<div class="summary-box">{summary}</div>',
        unsafe_allow_html=True,
    )

    # Strengths and gaps in two columns
    col_s, col_g = st.columns(2)

    with col_s:
        st.markdown(
            '<div class="info-card">'
            '<div class="info-card-title">💪 Key Strengths</div>'
            '<div class="tag-list">'
            + "".join(f'<span class="tag-strength">{s}</span>' for s in strengths)
            + "</div></div>",
            unsafe_allow_html=True,
        )

    with col_g:
        if gaps:
            st.markdown(
                '<div class="info-card">'
                '<div class="info-card-title">🔍 Skill Gaps</div>'
                '<div class="tag-list">'
                + "".join(f'<span class="tag-gap">{g}</span>' for g in gaps)
                + "</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="info-card">'
                '<div class="info-card-title">🔍 Skill Gaps</div>'
                '<div class="tag-list"><span class="tag-strength">No significant gaps ✅</span></div>'
                "</div>",
                unsafe_allow_html=True,
            )


# ─── Main Panel ───────────────────────────────────────────────────────────────
def _render_main() -> None:
    """Render the main panel: hero header, JD input, search, and results."""

    # Hero
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-title">🎯 Intelligent IT Job Matching</div>
            <div class="hero-subtitle">
                Paste a Job Description below — our RAG pipeline will surface the
                best-matching candidates from your CV database and explain
                <em>exactly</em> why they fit (or don't).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Status pills
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        cv_count = len(st.session_state.ingested_sources)
        st.markdown(
            f'<div class="step-badge">📁 {cv_count} CV{"s" if cv_count != 1 else ""} indexed</div>',
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            f'<div class="step-badge">🧩 {st.session_state.doc_count} chunks stored</div>',
            unsafe_allow_html=True,
        )
    with col_c:
        status = "🟢 Ready" if st.session_state.doc_count > 0 else "🔴 Empty – ingest CVs first"
        st.markdown(f'<div class="step-badge">{status}</div>', unsafe_allow_html=True)

    st.markdown("---")

    # JD Input
    st.markdown("### 📝 Job Description")
    jd_text = st.text_area(
        label="Job Description",
        placeholder=(
            "Paste the full Job Description here…\n\n"
            "Example:\n"
            "We are looking for a Senior Backend Engineer with 5+ years of Python experience,\n"
            "strong AWS knowledge (EC2, Lambda, RDS), and familiarity with Docker and CI/CD pipelines.\n"
            "Experience with FastAPI and PostgreSQL is highly preferred."
        ),
        height=220,
        label_visibility="collapsed",
        key="jd_input",
    )

    search_col, clear_col = st.columns([3, 1])

    with search_col:
        search_btn = st.button(
            "🔍 Find Matching Candidates",
            type="primary",
            use_container_width=True,
            disabled=(st.session_state.doc_count == 0),
        )

    with clear_col:
        if st.button("🧹 Clear Results", use_container_width=True):
            st.session_state.reports = []
            st.rerun()

    if st.session_state.doc_count == 0:
        st.info(
            "💡 **Getting started:** Upload CVs in the sidebar, click **Ingest CVs**, "
            "then paste a Job Description above and search."
        )

    # ── Search Execution ──────────────────────────────────────────────────────
    if search_btn and jd_text.strip():
        _run_search(jd_text.strip())
    elif search_btn:
        st.warning("⚠️ Please enter a Job Description before searching.")

    # ── Results ───────────────────────────────────────────────────────────────
    if st.session_state.reports:
        _render_results(st.session_state.reports)


def _run_search(jd_text: str) -> None:
    """Execute hybrid search + LLM generation and store results in session state."""
    from src.retrieval import hybrid_search
    from src.generation import generate_report
    from src.utils import TOP_K_RESULTS

    with st.spinner("🔎 Running hybrid search across CV database…"):
        try:
            retrieved_docs = hybrid_search(jd_text, k=TOP_K_RESULTS)
            unique_sources = {doc.metadata.get("source") for doc in retrieved_docs}
            st.info(
                f"✅ Retrieved {len(retrieved_docs)} chunks from "
                f"{len(unique_sources)} unique CV(s). Generating AI reports…"
            )
        except ValueError as exc:
            st.error(f"❌ Search failed: {exc}")
            return
        except Exception as exc:
            st.error(f"❌ Unexpected search error: {exc}")
            return

    with st.spinner("🤖 Groq LLM is evaluating each candidate…"):
        try:
            reports = generate_report(jd_text, retrieved_docs)
            st.session_state.reports = reports
            st.session_state.last_jd = jd_text
            st.rerun()
        except ValueError as exc:
            st.error(f"❌ {exc}")
        except Exception as exc:
            st.error(f"❌ Report generation failed: {exc}")


def _render_results(reports: List[Dict[str, Any]]) -> None:
    """Render search results as tabbed candidate cards."""
    st.markdown("---")
    st.markdown(f"### 🏆 Top {len(reports)} Matching Candidate(s)")

    if len(reports) == 1:
        _render_report_card(reports[0])
    else:
        tab_labels = [
            f"#{i+1} · {r.get('candidate_name', 'Unknown')[:20]} · {r.get('matching_score', 0)}%"
            for i, r in enumerate(reports)
        ]
        tabs = st.tabs(tab_labels)
        for tab, report in zip(tabs, reports):
            with tab:
                _render_report_card(report)

    # Raw JSON expander for debugging
    with st.expander("🔧 Raw JSON Reports (for debugging)", expanded=False):
        import json
        st.code(json.dumps(reports, indent=2, ensure_ascii=False), language="json")


# ─── App Entry Point ──────────────────────────────────────────────────────────
def main() -> None:
    """Main application entry point."""
    _init_session_state()
    _render_sidebar()
    _render_main()


if __name__ == "__main__":
    main()
else:
    # Streamlit calls this module as a script, so run main() at module level
    _init_session_state()
    _render_sidebar()
    _render_main()
