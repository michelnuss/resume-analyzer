"""Unit tests for the resume analyzer API."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.resume_analyzer_core.models import (
    AnalysisStatus,
    CandidateScore,
    RankingResult,
)


@pytest.fixture()
def _mock_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-4-6")


@pytest.fixture()
def client(_mock_env: None) -> TestClient:
    try:
        from api.main_sdk import app
    except ImportError:
        from api.main import app

    return TestClient(app)


def _fake_ranking(question: str = "test question", count: int = 1) -> RankingResult:
    candidates = [
        CandidateScore(
            candidate_id=f"RESUME-{i}",
            candidate_name=f"Candidate {i}",
            score=10 - i,
            reason="Strong Python background",
            status=AnalysisStatus.SUCCESS,
        )
        for i in range(count)
    ]
    return RankingResult(
        question=question,
        candidates=candidates,
        total_processed=count,
        total_submitted=count,
        total_tokens=500,
        total_cost_usd=0.01,
    )


@patch("api.res_app.ResumeAnalyzer.split_pdf_into_candidates", return_value=[(b"%PDF-single", "p1")])
@patch("api.res_app.read_file_bytes_from_uri", return_value=b"%PDF-fake-content")
@patch("api.res_app.ResumeAnalyzer")
def test_run_returns_ranking(
    mock_analyzer_cls: MagicMock,
    _mock_read: MagicMock,
    _mock_auto_split: MagicMock,
    client: TestClient,
) -> None:
    mock_analyzer_cls.return_value.rank_resumes.return_value = _fake_ranking()

    response = client.post(
        "/run",
        json={
            "inputs": {
                "file": {
                    "uri": "azure://container/resume.pdf",
                    "filename": "resume.pdf",
                    "contentType": "application/pdf",
                    "sizeBytes": 123,
                },
                "request": {"question": "Does this candidate know Python?"},
            }
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    result = body["outputs"]["result"]
    assert result["question"] == "test question"
    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["score"] == 10


@patch("api.res_app.ResumeAnalyzer.split_pdf_into_candidates", return_value=[(b"%PDF-single", "p1")])
@patch("api.res_app.read_file_bytes_from_uri", return_value=b"%PDF-fake-content")
@patch("api.res_app.ResumeAnalyzer")
def test_run_with_explicit_questions(
    mock_analyzer_cls: MagicMock,
    _mock_read: MagicMock,
    _mock_auto_split: MagicMock,
    _mock_env: None,
) -> None:
    from api.res_app import execute_sdk_run

    mock_analyzer_cls.return_value.rank_resumes.return_value = _fake_ranking()

    result = execute_sdk_run(
        {
            "uri": "azure://container/resume.pdf",
            "filename": "resume.pdf",
            "sizeBytes": 123,
            "contentType": "application/pdf",
        },
        {
            "question": "Overall fit",
            "questions": ["Python experience?", "Leadership skills?"],
        },
    )

    assert result["result"]["question"] == "test question"
    call_kwargs = mock_analyzer_cls.return_value.rank_resumes.call_args
    assert call_kwargs.kwargs["questions"] == ["Python experience?", "Leadership skills?"]


def test_sdk_manifest_matches_pac3r_contract() -> None:
    manifest_path = Path(__file__).resolve().parents[2] / "resume-analyzer.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    request_schema = manifest["inputs"]["request"]

    assert manifest["identifier"] == "resume-analyzer"
    assert manifest["version"] == "1.0.3"
    assert manifest["scope"] == "public"
    assert manifest["status"] == "beta"
    assert request_schema["required"] == ["question"]
    assert set(request_schema["properties"]) == {"question"}


@patch("api.res_app.ResumeAnalyzer.split_pdf_into_candidates", return_value=[(b"%PDF-single", "p1")])
@patch("api.res_app.read_file_bytes_from_uri", return_value=b"%PDF-fake-content")
@patch("api.res_app.ResumeAnalyzer")
def test_run_multiple_files_via_request(
    mock_analyzer_cls: MagicMock,
    _mock_read: MagicMock,
    _mock_auto_split: MagicMock,
    _mock_env: None,
) -> None:
    from api.res_app import execute_sdk_run

    mock_analyzer_cls.return_value.rank_resumes.return_value = _fake_ranking(count=3)

    result = execute_sdk_run(
        {
            "uri": "azure://container/resume1.pdf",
            "filename": "resume1.pdf",
            "contentType": "application/pdf",
            "sizeBytes": 123,
        },
        {
            "question": "Does this candidate know Python?",
            "files": [
                {
                    "uri": "azure://container/resume2.pdf",
                    "filename": "resume2.pdf",
                    "contentType": "application/pdf",
                },
                {
                    "uri": "azure://container/resume3.pdf",
                    "filename": "resume3.pdf",
                    "contentType": "application/pdf",
                },
            ],
        },
    )

    assert len(result["result"]["candidates"]) == 3
    # rank_resumes should have been called with all 3 resumes
    call_kwargs = mock_analyzer_cls.return_value.rank_resumes.call_args
    assert len(call_kwargs.kwargs["resumes"]) == 3


@patch("api.res_app.ResumeAnalyzer.split_pdf_by_pages")
@patch("api.res_app.read_file_bytes_from_uri", return_value=b"%PDF-fake-content")
@patch("api.res_app.ResumeAnalyzer")
def test_run_splits_pdf_by_pages_when_pages_per_resume_set(
    mock_analyzer_cls: MagicMock,
    _mock_read: MagicMock,
    mock_split: MagicMock,
    _mock_env: None,
) -> None:
    from api.res_app import execute_sdk_run

    mock_split.return_value = [
        (b"%PDF-chunk1", "p1-1"),
        (b"%PDF-chunk2", "p2-2"),
        (b"%PDF-chunk3", "p3-3"),
    ]
    mock_analyzer_cls.return_value.rank_resumes.return_value = _fake_ranking(count=3)

    execute_sdk_run(
        {
            "uri": "azure://container/batch.pdf",
            "filename": "batch.pdf",
            "contentType": "application/pdf",
            "sizeBytes": 999,
        },
        {
            "question": "Does this candidate know Python?",
            "pagesPerResume": 1,
        },
    )

    mock_split.assert_called_once_with(b"%PDF-fake-content", 1)
    call_kwargs = mock_analyzer_cls.return_value.rank_resumes.call_args
    resumes = call_kwargs.kwargs["resumes"]
    assert len(resumes) == 3
    assert resumes[0].filename == "batch p1-1.pdf"
    assert resumes[1].filename == "batch p2-2.pdf"
    assert resumes[2].filename == "batch p3-3.pdf"


@patch("api.res_app.ResumeAnalyzer.split_pdf_into_candidates")
@patch("api.res_app.read_file_bytes_from_uri", return_value=b"%PDF-fake-content")
@patch("api.res_app.ResumeAnalyzer")
def test_run_auto_splits_multi_candidate_pdf(
    mock_analyzer_cls: MagicMock,
    _mock_read: MagicMock,
    mock_auto_split: MagicMock,
    client: TestClient,
) -> None:
    # Auto-detect finds 3 candidates in the uploaded PDF
    mock_auto_split.return_value = [
        (b"%PDF-alice", "p1-2"),
        (b"%PDF-bob", "p3"),
        (b"%PDF-carol", "p4-5"),
    ]
    mock_analyzer_cls.return_value.rank_resumes.return_value = _fake_ranking(count=3)

    response = client.post(
        "/run",
        json={
            "inputs": {
                "file": {
                    "uri": "azure://container/all_resumes.pdf",
                    "filename": "all_resumes.pdf",
                    "contentType": "application/pdf",
                    "sizeBytes": 5000,
                },
                "request": {"question": "Does this candidate have 5 years experience?"},
            }
        },
    )

    assert response.status_code == 200
    mock_auto_split.assert_called_once_with(b"%PDF-fake-content")
    call_kwargs = mock_analyzer_cls.return_value.rank_resumes.call_args
    resumes = call_kwargs.kwargs["resumes"]
    assert len(resumes) == 3
    assert resumes[0].filename == "all_resumes p1-2.pdf"
    assert resumes[1].filename == "all_resumes p3.pdf"
    assert resumes[2].filename == "all_resumes p4-5.pdf"


class TestSplitPdfIntoCandidates:
    """Unit tests for the contact-info based auto-split logic."""

    @staticmethod
    def _build_pdf(pages: list[str]) -> bytes:
        """Build a minimal PDF with one text page per string."""
        import fitz

        doc = fitz.open()
        for text in pages:
            page = doc.new_page(width=612, height=792)
            page.insert_text((72, 72), text, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()
        return pdf_bytes

    def test_single_page_returns_original_bytes(self) -> None:
        from app.resume_analyzer_core.analyzer import ResumeAnalyzer

        pdf = self._build_pdf(["Alice alice@example.com 555-123-4567"])
        chunks = ResumeAnalyzer.split_pdf_into_candidates(pdf)
        assert len(chunks) == 1
        assert chunks[0][0] == pdf  # original bytes untouched
        assert chunks[0][1] == "p1"

    def test_two_candidates_different_emails(self) -> None:
        from app.resume_analyzer_core.analyzer import ResumeAnalyzer

        pdf = self._build_pdf([
            "Alice Smith\nalice@example.com\n555-111-2222",
            "Bob Jones\nbob@other.org\n555-333-4444",
        ])
        chunks = ResumeAnalyzer.split_pdf_into_candidates(pdf)
        assert len(chunks) == 2
        assert chunks[0][1] == "p1"
        assert chunks[1][1] == "p2"

    def test_multipage_resume_same_contact(self) -> None:
        from app.resume_analyzer_core.analyzer import ResumeAnalyzer

        pdf = self._build_pdf([
            "Alice Smith\nalice@example.com\n555-111-2222",
            "More about Alice\nalice@example.com",
            "Bob Jones\nbob@other.org\n555-333-4444",
        ])
        chunks = ResumeAnalyzer.split_pdf_into_candidates(pdf)
        assert len(chunks) == 2
        # Alice gets pages 1-2, Bob gets page 3
        assert chunks[0][1] == "p1-2"
        assert chunks[1][1] == "p3"

    def test_cover_letter_groups_with_resume(self) -> None:
        from app.resume_analyzer_core.analyzer import ResumeAnalyzer

        pdf = self._build_pdf([
            "Dear Hiring Manager\nAlice Smith\nalice@example.com",
            "Resume\nAlice Smith\nalice@example.com\nExperience...",
            "Bob Jones\nbob@other.org",
        ])
        chunks = ResumeAnalyzer.split_pdf_into_candidates(pdf)
        assert len(chunks) == 2
        assert chunks[0][1] == "p1-2"  # cover letter + resume
        assert chunks[1][1] == "p3"

    def test_page_without_contact_attaches_to_previous(self) -> None:
        from app.resume_analyzer_core.analyzer import ResumeAnalyzer

        pdf = self._build_pdf([
            "Alice Smith\nalice@example.com",
            "Continued skills and experience details...",  # no contact info
            "Bob Jones\nbob@other.org",
        ])
        chunks = ResumeAnalyzer.split_pdf_into_candidates(pdf)
        assert len(chunks) == 2
        assert chunks[0][1] == "p1-2"  # continuation stays with Alice
        assert chunks[1][1] == "p3"

    def test_no_contact_info_keeps_single_document(self) -> None:
        from app.resume_analyzer_core.analyzer import ResumeAnalyzer

        pdf = self._build_pdf([
            "Some text without identifiers",
            "More text without identifiers",
        ])
        chunks = ResumeAnalyzer.split_pdf_into_candidates(pdf)
        assert len(chunks) == 1
        assert chunks[0][0] == pdf  # original bytes
        assert chunks[0][1] == "p1-2"


def test_run_missing_question(client: TestClient) -> None:
    response = client.post(
        "/run",
        json={
            "inputs": {
                "file": {
                    "uri": "azure://container/resume.pdf",
                    "filename": "resume.pdf",
                    "sizeBytes": 123,
                },
                "request": {"question": ""},
            }
        },
    )

    assert response.status_code != 200
