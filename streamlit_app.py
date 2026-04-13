"""Streamlit frontend for the resume analyzer."""

import os
import re
import sys
import zipfile

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))

import streamlit as st
from resume_analyzer_core import AnalyzerConfig, ResumeAnalyzer, ResumeInput

st.set_page_config(page_title="Resume Analyzer", layout="wide")


def format_evidence_quotes(rationale: str, answer: str = "", reason: str = "") -> str:
    """Show proof as verbatim snippets in double quotes; fallback wraps best text."""
    raw = (rationale or "").strip()
    if raw:
        parts = re.findall(r'"([^"]*)"', raw)
        if parts:
            return " ".join(f'"{p.strip()}"' for p in parts if p.strip())
        return f'"{raw[:500]}"'
    for fallback in (answer, reason):
        if fallback and fallback.strip():
            return f'"{fallback.strip()[:500]}"'
    return '""'


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
for key, default in {
    "resumes": [],
    "batch_key": None,
    "results": None,
    "sub_questions": [],
    "last_mode": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Analyzer (cached across reruns)
# ---------------------------------------------------------------------------
@st.cache_resource
def build_analyzer() -> ResumeAnalyzer:
    azure_endpoint = os.getenv("AZURE_ENDPOINT", "").strip()
    azure_api_key = os.getenv("AZURE_API_KEY", "").strip()
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    if azure_endpoint:
        if not azure_api_key:
            st.error("AZURE_ENDPOINT is set but AZURE_API_KEY is missing in `.env`")
            st.stop()
        api_key = azure_api_key
    elif anthropic_api_key:
        api_key = anthropic_api_key
    else:
        st.error("No API credentials. Add AZURE_ENDPOINT + AZURE_API_KEY or ANTHROPIC_API_KEY to `.env`.")
        st.stop()

    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6").strip()
    fallback_raw = os.getenv("ANTHROPIC_FALLBACK_MODELS", "").strip()
    fallback_models = [m.strip() for m in fallback_raw.split(",") if m.strip()] if fallback_raw else []

    def _int_env(name: str, default: int) -> int:
        raw = os.getenv(name, "").strip()
        try:
            return int(raw) if raw else default
        except ValueError:
            return default

    max_text_raw = os.getenv("LLM_MAX_TEXT_CHARS", "").strip()
    max_text_chars = int(max_text_raw) if max_text_raw and max_text_raw.isdigit() else None

    return ResumeAnalyzer(
        AnalyzerConfig(
            api_key=api_key,
            model=model,
            azure_endpoint=azure_endpoint or None,
            fallback_models=fallback_models,
            max_parallel_requests=3,
            retry_attempts=_int_env("LLM_RATE_LIMIT_RETRY_ATTEMPTS", 3),
            max_text_chars=max_text_chars,
        )
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")

    azure_ep = os.getenv("AZURE_ENDPOINT", "").strip()
    model_name = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    if azure_ep:
        st.success("Azure AI Foundry connected")
        st.caption(f"Model: `{model_name}`")
    elif os.getenv("ANTHROPIC_API_KEY", "").strip():
        st.success("Anthropic API connected")
        st.caption(f"Model: `{model_name}`")
    else:
        st.error("No API configured — check `.env`")

    st.divider()

    max_parallel = st.slider(
        "Parallel LLM requests",
        min_value=1,
        max_value=10,
        value=3,
        help="Concurrent API calls. Higher = faster but may hit rate limits.",
    )

    st.divider()
    st.caption("API keys loaded from `.env`.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_resume_filename(name: str) -> str:
    name = re.sub(r'[/\\<>:"|?*]', "-", name).strip()
    return (name[:100] + ".pdf") if name else "resume.pdf"


def split_batch_pdf(file_bytes: bytes, filename: str) -> list[ResumeInput]:
    """Split batch PDF; names come from Table of Contents when present, else Candidate N."""
    toc_names = ResumeAnalyzer.extract_toc_candidate_names(file_bytes)
    chunks = ResumeAnalyzer.split_pdf_into_candidates(file_bytes)
    if len(chunks) <= 1:
        return [
            ResumeInput(
                pdf_bytes=file_bytes,
                filename=filename,
                metadata={"_content_kind": "pdf", "_toc_names_found": len(toc_names)},
            )
        ]

    resumes: list[ResumeInput] = []
    for i, (cb, label) in enumerate(chunks):
        toc_name = toc_names[i] if i < len(toc_names) else None
        if toc_name:
            resumes.append(
                ResumeInput(
                    pdf_bytes=cb,
                    candidate_name=toc_name,
                    filename=_safe_resume_filename(toc_name),
                    metadata={
                        "_content_kind": "pdf",
                        "_page_range": label,
                        "_from_toc": True,
                        "_toc_names_found": len(toc_names),
                    },
                )
            )
        else:
            resumes.append(
                ResumeInput(
                    pdf_bytes=cb,
                    filename=f"Candidate {i + 1}.pdf",
                    metadata={
                        "_content_kind": "pdf",
                        "_page_range": label,
                        "_from_toc": False,
                        "_toc_names_found": len(toc_names),
                    },
                )
            )
    return resumes


def extract_pdfs_from_zip(zip_file) -> list[ResumeInput]:
    resumes: list[ResumeInput] = []
    try:
        with zipfile.ZipFile(zip_file) as z:
            for name in sorted(z.namelist()):
                if name.lower().endswith(".pdf"):
                    resumes.append(
                        ResumeInput(pdf_bytes=z.read(name), filename=name, metadata={"_content_kind": "pdf"})
                    )
    except Exception as e:
        st.error(f"Failed to extract ZIP: {e}")
    return resumes


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("Resume Analyzer")

upload_mode = st.radio(
    "Upload mode",
    ["Batch PDF", "Individual resumes", "ZIP folder"],
    horizontal=True,
)

# Clear results when switching modes
if st.session_state.last_mode != upload_mode:
    st.session_state.resumes = []
    st.session_state.results = None
    st.session_state.sub_questions = []
    st.session_state.batch_key = None
    st.session_state.last_mode = upload_mode

resumes_for_analysis: list[ResumeInput] = []
num_to_analyze = 0

# ---------------------------------------------------------------------------
# Upload: Batch PDF
# ---------------------------------------------------------------------------
if upload_mode == "Batch PDF":
    st.info(
        "Upload a single PDF containing multiple resumes. Candidates are auto-detected by contact info (email / phone)."
    )
    batch_file = st.file_uploader("Choose batch PDF", type=["pdf"])

    if batch_file:
        file_key = f"{batch_file.name}_{batch_file.size}"
        if st.session_state.batch_key != file_key:
            with st.spinner("Splitting PDF and detecting resumes..."):
                st.session_state.resumes = split_batch_pdf(batch_file.read(), batch_file.name)
                st.session_state.batch_key = file_key
                st.session_state.results = None

        total = len(st.session_state.resumes)
        st.success(f"Detected **{total}** resumes in this PDF")
        toc_n = st.session_state.resumes[0].metadata.get("_toc_names_found", 0) if st.session_state.resumes else 0
        if toc_n > 0:
            matched = sum(1 for r in st.session_state.resumes if r.metadata.get("_from_toc") and r.candidate_name)
            st.info(
                f"Table of contents: **{toc_n}** names read — **{matched}** matched to split resumes in order. "
                f"(If counts differ, names align to resume order after the TOC pages.)"
            )
            if toc_n != total and total > 1:
                st.warning(
                    f"TOC lists **{toc_n}** names but the PDF was split into **{total}** resume blocks. "
                    f"Extra blocks keep auto-detected labels until names line up."
                )

        num_to_analyze = st.slider(
            "How many resumes to analyze?",
            min_value=1,
            max_value=total,
            value=min(total, 10),
            help="Start small to test, then increase.",
        )
        resumes_for_analysis = st.session_state.resumes[:num_to_analyze]

# ---------------------------------------------------------------------------
# Upload: Individual files
# ---------------------------------------------------------------------------
elif upload_mode == "Individual resumes":
    st.info("Upload multiple PDF / text files. Each file = one candidate.")
    uploaded_files = st.file_uploader(
        "Choose resume files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        resumes_for_analysis = []
        for uf in uploaded_files:
            is_pdf = uf.name.lower().endswith(".pdf")
            resumes_for_analysis.append(
                ResumeInput(
                    pdf_bytes=uf.read(),
                    filename=uf.name,
                    metadata={"_content_kind": "pdf" if is_pdf else "text"},
                )
            )
        st.success(f"**{len(resumes_for_analysis)}** resume(s) ready")
        num_to_analyze = len(resumes_for_analysis)

# ---------------------------------------------------------------------------
# Upload: ZIP folder
# ---------------------------------------------------------------------------
elif upload_mode == "ZIP folder":
    st.info("Upload a ZIP containing PDF resumes. Each PDF = one candidate.")
    zip_file = st.file_uploader("Choose ZIP file", type=["zip"])
    if zip_file:
        file_key = f"{zip_file.name}_{zip_file.size}"
        if st.session_state.batch_key != file_key:
            with st.spinner("Extracting PDFs from ZIP..."):
                st.session_state.resumes = extract_pdfs_from_zip(zip_file)
                st.session_state.batch_key = file_key
                st.session_state.results = None

        total = len(st.session_state.resumes)
        if total:
            st.success(f"**{total}** PDFs found in ZIP")
            num_to_analyze = st.slider(
                "How many resumes to analyze?",
                min_value=1,
                max_value=total,
                value=min(total, 10),
            )
            resumes_for_analysis = st.session_state.resumes[:num_to_analyze]
        else:
            st.warning("No PDFs found in ZIP file")

st.divider()

# ---------------------------------------------------------------------------
# Question input
# ---------------------------------------------------------------------------
question = st.text_area(
    "Evaluation question(s)",
    placeholder=(
        "Enter your question. Compound questions are automatically broken "
        "into sub-questions.\n\n"
        "Example: Does this candidate know Python and SQL? "
        "Do they have leadership experience?"
    ),
    height=100,
)

# ---------------------------------------------------------------------------
# Analyze
# ---------------------------------------------------------------------------
analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)

if analyze_clicked:
    if not question.strip():
        st.warning("Enter a question first.")
        st.stop()
    if not resumes_for_analysis:
        st.warning("Upload resumes first.")
        st.stop()

    analyzer = build_analyzer()
    analyzer.config.max_parallel_requests = max_parallel

    # Step 1: Decompose the question into atomic sub-questions
    with st.spinner("Breaking down your question..."):
        try:
            sub_questions = analyzer.decompose_question(question.strip())
        except Exception as e:
            st.error(f"**API connection failed:** {e}")
            st.info(
                "Check your `.env` file:\n"
                "- Is `AZURE_ENDPOINT` correct?\n"
                "- Is `AZURE_API_KEY` valid and not expired?\n"
                "- Is `ANTHROPIC_MODEL` a model deployed in your Azure AI Foundry project?"
            )
            st.stop()

    st.session_state.sub_questions = sub_questions

    st.subheader("Question Breakdown")
    for i, sq in enumerate(sub_questions, 1):
        st.success(f"**Q{i}:** {sq}")

    # Step 2: Run analysis (each sub-question x each resume, in parallel)
    total_calls = len(resumes_for_analysis) * len(sub_questions)
    st.info(
        f"Sending **{len(sub_questions)}** question(s) to **{num_to_analyze}** "
        f"resumes = **{total_calls}** LLM calls ({max_parallel} in parallel)"
    )

    with st.spinner(f"Analyzing {num_to_analyze} resumes... this may take a few minutes for large batches."):
        try:
            ranking = analyzer.rank_resumes(
                resumes=resumes_for_analysis,
                question=question.strip(),
                include_text=False,
                questions=sub_questions,
            )
        except Exception as e:
            st.error(f"**Analysis error:** {e}")
            st.stop()

    st.session_state.results = ranking


# ---------------------------------------------------------------------------
# Display results (persists across reruns via session_state)
# ---------------------------------------------------------------------------
ranking = st.session_state.results
sub_questions = st.session_state.sub_questions

if ranking and sub_questions:
    st.divider()

    st.success(
        f"Done — {ranking.total_processed}/{ranking.total_submitted} resumes analyzed  |  "
        f"{ranking.total_tokens:,} tokens  |  ${ranking.total_cost_usd:.4f}"
    )

    if ranking.errors:
        with st.expander(f"Errors ({len(ranking.errors)})"):
            for err in ranking.errors:
                st.warning(err)

    # --- Question legend ---------------------------------------------------
    st.subheader("Question Key")
    for i, sq in enumerate(sub_questions, 1):
        st.markdown(f"**Q{i}:** {sq}")

    # --- Build results table -----------------------------------------------
    st.subheader("Results")
    st.caption("Scroll horizontally to see all columns. Evidence shows verbatim resume excerpts in quotes.")

    rows = []
    for candidate in ranking.candidates:
        row: dict[str, object] = {"Candidate": candidate.candidate_name}

        for i, sub in enumerate(candidate.sub_scores):
            qi = f"Q{i + 1}"
            row[qi] = sub.score
            row[f"{qi} Evidence"] = format_evidence_quotes(sub.rationale, sub.answer, sub.reason)

        row["Ranking"] = candidate.score
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values("Ranking", ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df.index.name = "Rank"

    col_config: dict[str, object] = {
        "Candidate": st.column_config.TextColumn("Candidate", width="medium"),
        "Ranking": st.column_config.NumberColumn("Ranking", format="%d / 10"),
    }
    for i in range(len(sub_questions)):
        qi = f"Q{i + 1}"
        col_config[qi] = st.column_config.NumberColumn(qi, format="%d / 10")
        col_config[f"{qi} Evidence"] = st.column_config.TextColumn(f"{qi} Evidence", width="large")

    st.dataframe(
        df,
        use_container_width=True,
        column_config=col_config,
        height=min(len(df) * 40 + 60, 600),
    )

    # --- Download CSV ------------------------------------------------------
    csv_data = df.to_csv()
    st.download_button(
        "Download results as CSV",
        data=csv_data,
        file_name="resume_analysis_results.csv",
        mime="text/csv",
    )

    # --- Expandable detail per candidate -----------------------------------
    st.subheader("Detailed Evidence")

    for rank_idx, candidate in enumerate(ranking.candidates, 1):
        with st.expander(f"#{rank_idx} — {candidate.candidate_name}  (Ranking: {candidate.score}/10)"):
            for sub in candidate.sub_scores:
                st.markdown(f"**Q:** {sub.question}")
                cols = st.columns([1, 1, 4])
                cols[0].metric("Score", f"{sub.score}/10")
                cols[1].metric("Confidence", sub.confidence_level or "—")
                cols[2].markdown(f"**Answer:** {sub.answer}")
                st.markdown("**Evidence:** " + format_evidence_quotes(sub.rationale, sub.answer, sub.reason))
                st.divider()
