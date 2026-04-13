"""REST routes for the Resume Analyzer API.

Supports:
- Individual resume uploads (multiple files)
- Batch PDF upload (auto-split + TOC name extraction)
- Compound question decomposition
- Limit on how many resumes to analyze (maxResumes)
"""

import re

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.responses import JSONResponse

from api.config import build_config
from api.serializers import serialize_ranking

try:
    from app.resume_analyzer_core import ResumeAnalyzer, ResumeInput
except ImportError:
    from resume_analyzer_core import ResumeAnalyzer, ResumeInput

router = APIRouter(prefix="/api", tags=["api"])


def _safe_filename(name: str) -> str:
    name = re.sub(r'[/\\<>:"|?*]', "-", name).strip()
    return (name[:100] + ".pdf") if name else "resume.pdf"


def _build_resumes_from_pdf(
    file_bytes: bytes,
    filename: str,
    pages_per_resume: int,
) -> list[ResumeInput]:
    """Split a batch PDF into ResumeInput objects, using TOC names when available."""
    toc_names = ResumeAnalyzer.extract_toc_candidate_names(file_bytes)

    if pages_per_resume > 0:
        chunks = ResumeAnalyzer.split_pdf_by_pages(file_bytes, pages_per_resume)
    else:
        chunks = ResumeAnalyzer.split_pdf_into_candidates(file_bytes)

    if len(chunks) <= 1:
        toc_name = toc_names[0] if toc_names else None
        return [
            ResumeInput(
                pdf_bytes=file_bytes,
                candidate_name=toc_name,
                filename=filename,
                metadata={"_content_kind": "pdf"},
            )
        ]

    resumes: list[ResumeInput] = []
    for i, (cb, label) in enumerate(chunks):
        toc_name = toc_names[i] if i < len(toc_names) else None
        resumes.append(
            ResumeInput(
                pdf_bytes=cb,
                candidate_name=toc_name,
                filename=_safe_filename(toc_name) if toc_name else f"Candidate {i + 1}.pdf",
                metadata={
                    "_content_kind": "pdf",
                    "_page_range": label,
                    "_from_toc": bool(toc_name),
                },
            )
        )
    return resumes


@router.get("/health")
async def health() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}


@router.post("/analyze")
async def analyze(
    files: list[UploadFile] = File(...),
    question: str = Form(...),
    include_text: bool = Form(default=False, alias="includeText"),
    pages_per_resume: int = Form(default=0, alias="pagesPerResume"),
    max_resumes: int = Form(default=0, alias="maxResumes"),
) -> JSONResponse:
    """Analyze uploaded resumes against evaluation question(s).

    Accepts one or more files (individual PDFs/text, or a single batch PDF).
    Batch PDFs are auto-split by contact-info boundaries and candidate names
    are read from the Table of Contents when present.

    The question is automatically decomposed into atomic sub-questions when
    it contains multiple requirements (e.g. "Python and SQL" → two questions).

    Args:
        files: PDF or text files to analyze.
        question: Evaluation question (compound questions auto-decomposed).
        includeText: Return extracted resume text in the response.
        pagesPerResume: Fixed page-count split (0 = auto-detect boundaries).
        maxResumes: Limit how many resumes to analyze (0 = all).

    Returns:
        JSON with candidates, subQuestions, summary, and errors.

    """
    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="question is required")

    if not files:
        raise HTTPException(status_code=400, detail="at least one file is required")

    try:
        config = build_config()
        analyzer = ResumeAnalyzer(config)

        # --- Build resume list from uploaded files -------------------------
        resumes: list[ResumeInput] = []

        for upload_file in files:
            file_bytes = await upload_file.read()
            filename = upload_file.filename or "resume"

            if not file_bytes:
                continue

            is_pdf = filename.lower().endswith(".pdf") or upload_file.content_type == "application/pdf"

            if is_pdf:
                resumes.extend(_build_resumes_from_pdf(file_bytes, filename, pages_per_resume))
            else:
                resumes.append(
                    ResumeInput(
                        pdf_bytes=file_bytes,
                        filename=filename,
                        metadata={"_content_kind": "text"},
                    )
                )

        if not resumes:
            raise HTTPException(status_code=400, detail="no valid resumes found")

        # --- Apply maxResumes limit ----------------------------------------
        total_detected = len(resumes)
        if max_resumes > 0:
            resumes = resumes[:max_resumes]

        # --- Decompose question --------------------------------------------
        sub_questions = analyzer.decompose_question(question.strip())

        # --- Analyze -------------------------------------------------------
        ranking = analyzer.rank_resumes(
            resumes=resumes,
            question=question.strip(),
            include_text=include_text,
            questions=sub_questions,
        )

        result = serialize_ranking(ranking, include_text=include_text)
        result["subQuestions"] = sub_questions
        result["totalDetected"] = total_detected

        return JSONResponse(content={"result": result})

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {e!s}") from e
