"""
Module 4 – LLM-Powered Candidate Evaluation Report Generator.

Accepts retrieved CV chunks and a Job Description, groups chunks by
candidate (source file), and generates a structured JSON evaluation report
for each candidate via a Groq-hosted LLM (llama-3.3-70b-versatile).

Each report includes:
    - Inferred candidate name
    - Matching score (0–100)
    - Top strengths (evidence-backed, from CV content)
    - Identified skill gaps (required by JD but absent from CV)
    - A concise professional summary

Typical usage::

    from src.retrieval import hybrid_search
    from src.generation import generate_report

    docs = hybrid_search(jd_text, k=5)
    reports = generate_report(jd_text, docs)
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from src.utils import GROQ_API_KEY, get_logger

logger = get_logger(__name__)

# ─── LLM Configuration ─────────────────────────────────────────────────────────
_MODEL_NAME: str = "llama-3.3-70b-versatile"
_TEMPERATURE: float = 0.1       # Low temperature for deterministic, factual output
_MAX_TOKENS: int = 2048         # Sufficient for detailed per-candidate reports

# Maximum characters of CV content fed to the LLM per candidate
# (guards against context-window overflow for very large CVs)
_MAX_CV_EXCERPT_CHARS: int = 4000


# ─── Prompt Template ───────────────────────────────────────────────────────────

_EVALUATION_PROMPT = """\
You are a senior IT recruitment specialist with deep technical expertise.
Your task is to evaluate a candidate's CV against a provided job description
and generate a precise, structured assessment.

## Job Description
{job_description}

## Candidate CV Excerpt
Source File: {source_file}

{cv_excerpt}

## Instructions
Carefully analyse the CV excerpt against every requirement in the job description.
Return your assessment as a **single valid JSON object** with this exact structure:

{{
  "candidate_name": "<full name inferred from CV header, or 'Unknown' if not found>",
  "source_file": "{source_file}",
  "matching_score": <integer 0-100>,
  "strengths": [
    "<specific strength with evidence from CV>",
    "<specific strength with evidence from CV>",
    "..."
  ],
  "skill_gaps": [
    "<skill/technology required by JD but not evidenced in CV>",
    "..."
  ],
  "summary": "<2-3 sentence professional assessment highlighting overall fit, key differentiators, and suitability for the role>"
}}

Scoring rubric for matching_score:
  90-100: Near-perfect match, meets almost all requirements with strong evidence
  70-89:  Strong candidate, matches most core requirements with minor gaps
  50-69:  Moderate fit, meets foundational requirements but has notable gaps
  30-49:  Marginal fit, meets some requirements but significant gaps exist
  0-29:   Poor match, fundamental skill misalignments

Rules:
- Be specific and evidence-based. Quote or reference actual CV content in strengths.
- strengths: Provide 3-5 items. Each must be verifiable from the CV text.
- skill_gaps: Only list gaps that the JD explicitly requires. Return [] if none.
- Do NOT add markdown, code fences, or any text outside the JSON object.
- Return ONLY the JSON object.
"""


def build_prompt_template() -> PromptTemplate:
    """
    Construct the LangChain PromptTemplate for candidate evaluation.

    Returns:
        A :class:`~langchain_core.prompts.PromptTemplate` with input variables:
        ``job_description``, ``cv_excerpt``, and ``source_file``.
    """
    return PromptTemplate(
        input_variables=["job_description", "cv_excerpt", "source_file"],
        template=_EVALUATION_PROMPT,
    )


# ─── LLM Client ────────────────────────────────────────────────────────────────


def get_llm() -> ChatGroq:
    """
    Initialise and return the Groq LLM client.

    Returns:
        A configured :class:`~langchain_groq.ChatGroq` instance.

    Raises:
        ValueError: If ``GROQ_API_KEY`` is not set in the environment.
    """
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is not configured. "
            "Please add your API key to the .env file. "
            "Get a free key at: https://console.groq.com"
        )
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=_MODEL_NAME,
        temperature=_TEMPERATURE,
        max_tokens=_MAX_TOKENS,
    )


# ─── Response Parsing ──────────────────────────────────────────────────────────


def _parse_llm_response(response_text: str, source_file: str) -> Dict[str, Any]:
    """
    Parse the LLM's raw string response into a validated Python dictionary.

    Applies two fallback strategies:
    1. Strip any accidental markdown code fences and attempt ``json.loads``.
    2. Use regex to locate the first ``{...}`` JSON block in the response.

    If both strategies fail, returns a safe error-state report so the
    application can continue processing remaining candidates.

    Args:
        response_text: Raw content string returned by the LLM.
        source_file: Source filename, used as fallback value in error reports.

    Returns:
        A :class:`dict` representing the structured candidate evaluation report.
    """
    # Remove markdown code fences if the LLM wrapped its output
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", response_text).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: extract first JSON object via regex
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    logger.warning(
        "Failed to parse JSON response for '%s'. Using error-state report.", source_file
    )
    return {
        "candidate_name": "Unknown",
        "source_file": source_file,
        "matching_score": 0,
        "strengths": [],
        "skill_gaps": ["Evaluation failed – could not parse LLM response."],
        "summary": (
            f"Automatic evaluation failed for '{source_file}'. "
            f"Raw LLM output (first 300 chars): {response_text[:300]}"
        ),
    }


# ─── Candidate Grouping ────────────────────────────────────────────────────────


def _group_chunks_by_source(
    documents: List[Document],
) -> Dict[str, List[Document]]:
    """
    Group retrieved document chunks by their originating source PDF filename.

    The retrieval pipeline may return multiple chunks from the same candidate's
    CV. This function aggregates them so the LLM receives a consolidated view
    of each candidate rather than evaluating individual fragments.

    Args:
        documents: Retrieved :class:`~langchain.schema.Document` chunks.

    Returns:
        A :class:`dict` mapping each source filename to its list of chunks,
        preserving the original retrieval rank order within each group.
    """
    grouped: Dict[str, List[Document]] = {}
    for doc in documents:
        source = doc.metadata.get("source", "unknown.pdf")
        grouped.setdefault(source, []).append(doc)
    return grouped


# ─── Main Generation Pipeline ──────────────────────────────────────────────────


def generate_report(
    jd_text: str,
    retrieved_docs: List[Document],
) -> List[Dict[str, Any]]:
    """
    Generate structured candidate evaluation reports from retrieved CV chunks.

    For each unique source CV, the function:
    1. Concatenates all retrieved chunks into a single excerpt (up to ``_MAX_CV_EXCERPT_CHARS``).
    2. Formats the evaluation prompt with the JD and excerpt.
    3. Invokes the Groq LLM and parses the JSON response.
    4. Returns all reports sorted by descending ``matching_score``.

    Args:
        jd_text: The original Job Description text.
        retrieved_docs: Ranked :class:`~langchain.schema.Document` chunks
            from :func:`~src.retrieval.hybrid_search`.

    Returns:
        A :class:`list` of evaluation report dictionaries, one per unique
        source CV, sorted by ``matching_score`` descending.

    Raises:
        ValueError: If ``retrieved_docs`` is empty or the Groq API key is missing.
    """
    if not retrieved_docs:
        raise ValueError(
            "No retrieved documents provided. Run hybrid_search() before generate_report()."
        )

    llm = get_llm()
    prompt_template = build_prompt_template()
    grouped = _group_chunks_by_source(retrieved_docs)

    reports: List[Dict[str, Any]] = []

    for source_file, chunks in grouped.items():
        # Concatenate chunks with separators, truncate to protect context window
        cv_excerpt = "\n\n---\n\n".join(
            chunk.page_content for chunk in chunks
        )[:_MAX_CV_EXCERPT_CHARS]

        prompt = prompt_template.format(
            job_description=jd_text,
            cv_excerpt=cv_excerpt,
            source_file=source_file,
        )

        try:
            logger.info("Generating evaluation report for: %s", source_file)
            response = llm.invoke(prompt)
            report = _parse_llm_response(response.content, source_file)
            report["source_file"] = source_file  # Ensure accuracy
            reports.append(report)

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "LLM call failed for '%s': %s. Appending error-state report.",
                source_file,
                exc,
            )
            reports.append(
                {
                    "candidate_name": "Unknown",
                    "source_file": source_file,
                    "matching_score": 0,
                    "strengths": [],
                    "skill_gaps": [],
                    "summary": f"Report generation failed for this candidate: {exc}",
                }
            )

    # Sort by matching score, highest first
    reports.sort(key=lambda r: r.get("matching_score", 0), reverse=True)
    logger.info("Generation complete. Produced %d candidate reports.", len(reports))
    return reports


# ─── Markdown Rendering ────────────────────────────────────────────────────────


def format_report_markdown(report: Dict[str, Any]) -> str:
    """
    Render a structured candidate evaluation report as formatted Markdown.

    Designed for display within the Streamlit interface's candidate tabs.
    Includes emoji indicators for quick visual scanning.

    Args:
        report: Evaluation report dictionary from :func:`generate_report`.

    Returns:
        A Markdown-formatted string ready for ``st.markdown()`` rendering.
    """
    name = report.get("candidate_name", "Unknown")
    source = report.get("source_file", "N/A")
    summary = report.get("summary", "No summary available.")
    strengths = report.get("strengths", [])
    gaps = report.get("skill_gaps", [])

    strengths_md = (
        "\n".join(f"- ✅ {s}" for s in strengths)
        if strengths
        else "- No specific strengths identified."
    )
    gaps_md = (
        "\n".join(f"- ❌ {g}" for g in gaps)
        if gaps
        else "- ✅ No significant skill gaps identified."
    )

    return (
        f"### 👤 {name}\n"
        f"**Source:** `{source}`\n\n"
        f"**📋 Assessment**\n\n{summary}\n\n"
        f"**💪 Key Strengths**\n\n{strengths_md}\n\n"
        f"**🔍 Skill Gaps**\n\n{gaps_md}"
    )
