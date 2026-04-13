"""Serialization helpers for resume analysis results."""

from typing import Any

try:
    from app.resume_analyzer_core.models import CandidateScore, RankingResult
except ImportError:
    from resume_analyzer_core.models import CandidateScore, RankingResult


def _serialize_candidate(candidate: CandidateScore, include_text: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "candidateId": candidate.candidate_id,
        "candidateName": candidate.candidate_name,
        "score": candidate.score,
        "reason": candidate.reason,
        "status": candidate.status.value,
        "metadata": candidate.metadata,
    }
    if candidate.sub_scores:
        payload["subScores"] = [
            {
                "question": sub.question,
                "score": sub.score,
                "reason": sub.reason,
                "status": sub.status.value,
                "confidenceLevel": sub.confidence_level,
                "answer": sub.answer,
                "rationale": sub.rationale,
            }
            for sub in candidate.sub_scores
        ]
    if include_text and candidate.extracted_text:
        payload["extractedText"] = candidate.extracted_text
    return payload


def serialize_ranking(ranking: RankingResult, include_text: bool) -> dict[str, Any]:
    return {
        "question": ranking.question,
        "subQuestions": ranking.sub_questions,
        "candidates": [_serialize_candidate(c, include_text=include_text) for c in ranking.candidates],
        "summary": {
            "totalProcessed": ranking.total_processed,
            "totalSubmitted": ranking.total_submitted,
            "successRate": ranking.success_rate,
            "totalTokens": ranking.total_tokens,
            "totalCostUsd": ranking.total_cost_usd,
        },
        "errors": ranking.errors,
    }
