"""Core data models for resume analysis."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    from enum import StrEnum
except ImportError:
    class StrEnum(str, Enum):  # noqa: UP042
        """Python 3.10 compatibility fallback."""


class AnalysisStatus(StrEnum):
    """Status of a resume analysis."""

    SUCCESS = "success"
    PDF_ERROR = "pdf_error"
    NO_TEXT = "no_text"
    API_ERROR = "api_error"


@dataclass
class AnalyzerConfig:
    """Configuration for the resume analyzer.

    Attributes:
        api_key: Anthropic API key or Azure API key.
        model: Claude model ID (default: 'claude-sonnet-4-6').
        azure_endpoint: Optional Azure endpoint URL for Anthropic models.
            If provided, uses Azure-hosted Anthropic instead of direct API.
        fallback_models: Optional list of fallback model IDs.
        max_parallel_requests: Maximum concurrent API requests (default: 8).
        retry_attempts: Number of retry attempts for rate limits (default: 3).
        max_text_chars: Optional max characters to send per resume.
            Use None or 0 to send full extracted text (default: None).

    """

    api_key: str
    model: str = "claude-sonnet-4-6"
    azure_endpoint: str | None = None
    fallback_models: list[str] = field(default_factory=list)
    max_parallel_requests: int = 8
    retry_attempts: int = 3
    max_text_chars: int | None = None


@dataclass
class ResumeInput:
    """Input for a single resume to analyze.

    Attributes:
        pdf_bytes: Raw PDF file bytes.
        candidate_id: Optional identifier for the candidate.
        candidate_name: Optional name for the candidate (derived from filename if not provided).
        filename: Original filename (used for name derivation).
        metadata: Optional additional metadata to attach.

    """

    pdf_bytes: bytes
    candidate_id: str | None = None
    candidate_name: str | None = None
    filename: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SubQuestionScore:
    """Score result for a single sub-question evaluated against a candidate.

    Attributes:
        question: The atomic sub-question that was evaluated.
        score: Score from 0-10 (higher = better match).
        reason: Brief explanation for the score.
        status: Analysis status (success, pdf_error, no_text, api_error).
        confidence_level: "High", "Medium", or "Low" evidence confidence.
        answer: Concise direct answer to the question.
        rationale: Evidence-based reasoning with exact quotes from the text.

    """

    question: str
    score: int
    reason: str
    status: AnalysisStatus
    confidence_level: str = ""
    answer: str = ""
    rationale: str = ""


@dataclass
class CandidateScore:
    """Score result for a single candidate.

    Attributes:
        candidate_id: Unique identifier for the candidate.
        candidate_name: Name of the candidate.
        score: Score from 0-10 (higher = better match). When sub-questions are
            present this is the average of successful sub-question scores.
        reason: Brief explanation for the score.
        status: Analysis status (success, pdf_error, no_text, api_error).
        metadata: Any additional metadata from input.
        extracted_text: The text extracted from the resume (if requested).
        sub_scores: Per-sub-question breakdown when a compound question was decomposed.

    """

    candidate_id: str
    candidate_name: str
    score: int
    reason: str
    status: AnalysisStatus
    metadata: dict[str, Any] = field(default_factory=dict)
    extracted_text: str | None = None
    sub_scores: list[SubQuestionScore] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Result of analyzing a single resume.

    Attributes:
        candidate_id: Unique identifier for the candidate.
        candidate_name: Name of the candidate.
        score: Score from 0-10 (higher = better match).
        reason: Brief explanation for the score.
        status: Analysis status.
        tokens_used: Total tokens consumed.
        cost_usd: Estimated cost in USD.
        extracted_text: The text extracted from the resume.
        confidence_level: "High", "Medium", or "Low" evidence confidence.
        answer: Concise direct answer to the question.
        rationale: Evidence-based reasoning with exact quotes from the text.

    """

    candidate_id: str
    candidate_name: str
    score: int
    reason: str
    status: AnalysisStatus
    tokens_used: int = 0
    cost_usd: float = 0.0
    extracted_text: str = ""
    confidence_level: str = ""
    answer: str = ""
    rationale: str = ""


@dataclass
class RankingResult:
    """Result of ranking multiple resumes.

    Attributes:
        question: The original prompt/question used for ranking.
        sub_questions: Atomic sub-questions derived from the original question.
        candidates: List of scored candidates, sorted by score (highest first).
        total_processed: Number of resumes successfully processed.
        total_submitted: Number of resumes submitted for analysis.
        total_tokens: Total tokens consumed across all analyses.
        total_cost_usd: Total estimated cost in USD.
        errors: List of error messages for failed analyses.

    """

    question: str
    candidates: list[CandidateScore]
    total_processed: int
    total_submitted: int
    sub_questions: list[str] = field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        """Percentage of resumes successfully analyzed."""
        if self.total_submitted == 0:
            return 0.0
        return (self.total_processed / self.total_submitted) * 100
