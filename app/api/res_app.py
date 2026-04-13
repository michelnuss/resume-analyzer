"""Optional SDK app wrapper around resume analysis.

This module is only used when running behind an optional SDK layer.
It is not required for standalone FastAPI or Streamlit usage.
"""

import re
from pathlib import Path
from typing import Any

from api.config import build_config
from api.file_utils import is_text_upload, read_file_bytes_from_uri
from api.serializers import serialize_ranking

try:
    from app.resume_analyzer_core import ResumeAnalyzer, ResumeInput
except ImportError:
    from resume_analyzer_core import ResumeAnalyzer, ResumeInput

try:
    from platform_sdk.app import App, ExecutionMode
    from platform_sdk.execution import AppScope, AppStatus
    from platform_sdk.inputs import FieldSpec, FileInput, ObjectInput
    from platform_sdk.outputs import ObjectOutput

    _HAS_PLATFORM_SDK = True
except ImportError:
    _HAS_PLATFORM_SDK = False


def _safe_filename(name: str) -> str:
    name = re.sub(r'[/\\<>:"|?*]', "-", name).strip()
    return (name[:100] + ".pdf") if name else "resume.pdf"


def _build_resumes_from_pdf(
    file_bytes: bytes,
    filename: str | None,
    pages_per_resume: int,
) -> list[ResumeInput]:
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

    base_stem = Path(filename).stem if filename else "resume"
    resumes: list[ResumeInput] = []
    for i, (cb, label) in enumerate(chunks):
        toc_name = toc_names[i] if i < len(toc_names) else None
        chunk_filename = _safe_filename(toc_name) if toc_name else f"{base_stem} {label}.pdf"
        resumes.append(
            ResumeInput(
                pdf_bytes=cb,
                candidate_name=toc_name,
                filename=chunk_filename,
                metadata={
                    "_content_kind": "pdf",
                    "_page_range": label,
                    "_from_toc": bool(toc_name),
                },
            )
        )
    return resumes


def execute_sdk_run(file: dict | None, request: dict) -> dict:
    """Core Platform SDK ``run`` logic. Returns ``{"result": ...}`` (inner payload).

    Used by :class:`ResumeAnalyzerApp` and by ``main_sdk`` when ``platform_sdk``
    is not installed (local ``POST /run`` fallback).
    """
    question = str(request.get("question", "")).strip()
    include_text = bool(request.get("includeText"))
    raw_questions = request.get("questions")
    questions: list[str] | None = None
    if isinstance(raw_questions, list) and raw_questions:
        questions = [str(q).strip() for q in raw_questions if str(q).strip()]

    if not question and not questions:
        raise ValueError("question is required")

    file_descriptors: list[dict] = []
    if file and file.get("uri"):
        file_descriptors.append(file)
    extra_files = request.get("files")
    if isinstance(extra_files, list):
        for f in extra_files:
            if isinstance(f, dict) and f.get("uri"):
                file_descriptors.append(f)

    if not file_descriptors:
        raise ValueError("at least one file with a uri is required")

    raw_ppr = request.get("pagesPerResume")
    pages_per_resume = int(raw_ppr) if raw_ppr and int(raw_ppr) > 0 else 0

    raw_max = request.get("maxResumes")
    max_resumes = int(raw_max) if raw_max and int(raw_max) > 0 else 0

    resumes: list[ResumeInput] = []
    for fd in file_descriptors:
        uri = fd.get("uri", "")
        filename = fd.get("filename") or None
        content_type = fd.get("contentType") or fd.get("content_type") or None

        file_bytes = read_file_bytes_from_uri(uri)
        if not file_bytes:
            raise ValueError(f"uploaded file is empty: {filename or uri}")

        content_kind = "text" if is_text_upload(filename, content_type, file_bytes) else "pdf"

        if content_kind == "pdf":
            resumes.extend(_build_resumes_from_pdf(file_bytes, filename, pages_per_resume))
        else:
            metadata: dict[str, Any] = {"_content_kind": content_kind}
            if content_type:
                metadata["_content_type"] = content_type
            resumes.append(ResumeInput(pdf_bytes=file_bytes, filename=filename, metadata=metadata))

    total_detected = len(resumes)
    if max_resumes > 0:
        resumes = resumes[:max_resumes]

    config = build_config()
    analyzer = ResumeAnalyzer(config)

    sub_questions = questions if questions else analyzer.decompose_question(question)

    ranking = analyzer.rank_resumes(
        resumes=resumes,
        question=question or (sub_questions[0] if sub_questions else ""),
        include_text=include_text,
        questions=sub_questions,
    )
    result = serialize_ranking(ranking, include_text=include_text)
    result["totalDetected"] = total_detected
    return {"result": result}


if _HAS_PLATFORM_SDK:

    class ResumeAnalyzerApp(App):
        """Platform SDK app wrapper around resume analysis."""

        identifier: str = "resume-analyzer"
        id: str = identifier
        name: str = "Resume Analyzer"
        description: str = (
            "Enter one hiring question (simple or compound). The app breaks compound "
            "questions into parts and scores each resume against each part."
        )
        version: str = "1.0.3"
        scope: AppScope = AppScope.PUBLIC
        status: AppStatus = AppStatus.BETA
        execution_mode: ExecutionMode = ExecutionMode.SYNC

        inputs: dict = {  # noqa: RUF012
            "file": FileInput(
                accepted_content_types=[
                    "application/pdf",
                    "text/plain",
                    "text/csv",
                    "text/markdown",
                    "application/json",
                    "application/xml",
                ]
            ),
            "request": ObjectInput(
                fields={
                    "question": FieldSpec(
                        str,
                        description=(
                            "Your evaluation question. You can ask several things in one sentence "
                            "(e.g. Python and SQL experience). The system uses an "
                            "LLM to split that into separate questions and scores each resume "
                            "against each part."
                        ),
                    ),
                },
                required=["question"],
            ),
        }

        outputs: dict = {  # noqa: RUF012
            "result": ObjectOutput(
                fields={
                    "question": str,
                    "subQuestions": list,
                    "candidates": list,
                    "summary": dict,
                    "errors": list,
                    "totalDetected": int,
                }
            )
        }

        icon: str = ""

        def run(self, file: dict, request: dict) -> dict:
            return execute_sdk_run(file, request)

else:

    class ResumeAnalyzerApp:  # type: ignore[no-redef]
        """Stub when platform_sdk is not installed (use ``execute_sdk_run`` + ``main_sdk`` fallback)."""

        def run(self, file: dict, request: dict) -> dict:
            return execute_sdk_run(file, request)
