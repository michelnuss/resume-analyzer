"""Core resume analyzer implementation."""

import hashlib
import io
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import anthropic
import fitz  # PyMuPDF
import pdfplumber

from .models import (
    AnalysisResult,
    AnalysisStatus,
    AnalyzerConfig,
    CandidateScore,
    RankingResult,
    ResumeInput,
    SubQuestionScore,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Contact-info extraction for automatic resume boundary detection
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?)?"  # optional country code
    r"\(?\d{3}\)?[-.\s]?"  # area code
    r"\d{3}[-.\s]?\d{4}"  # number
)


def _extract_contact_signals(text: str) -> set[str]:
    """Return normalised email addresses and phone numbers found in *text*."""
    emails = {e.lower() for e in _EMAIL_RE.findall(text)}
    phones: set[str] = set()
    for raw in _PHONE_RE.findall(text):
        digits = re.sub(r"\D", "", raw)
        if len(digits) >= 10:
            phones.add(digits[-10:])
    return emails | phones


# Pricing table for cost estimation (per 1K tokens)
PRICE_TABLE = {
    "claude-opus-4-6": {"prompt_per_1k": 0.015, "completion_per_1k": 0.075},
    "claude-sonnet-4-6": {"prompt_per_1k": 0.003, "completion_per_1k": 0.015},
    "claude-haiku-4-5-20251001": {"prompt_per_1k": 0.0008, "completion_per_1k": 0.004},
}


class ResumeAnalyzer:
    """Analyze and rank resumes against a prompt/question using Claude.

    Example usage:
        ```python
        from resume_analyzer_core import ResumeAnalyzer, AnalyzerConfig, ResumeInput

        config = AnalyzerConfig(api_key="sk-ant-...")
        analyzer = ResumeAnalyzer(config)

        # Analyze a single resume
        with open("resume.pdf", "rb") as f:
            result = analyzer.analyze_single(
                resume=ResumeInput(pdf_bytes=f.read(), filename="resume.pdf"),
                question="Does this candidate have Python experience?",
            )
        print(f"Score: {result.score}, Reason: {result.reason}")

        # Rank multiple resumes
        resumes = [
            ResumeInput(pdf_bytes=open(f, "rb").read(), filename=f)
            for f in ["resume1.pdf", "resume2.pdf", "resume3.pdf"]
        ]
        ranking = analyzer.rank_resumes(
            resumes=resumes, question="Does this candidate have Python experience?"
        )
        for candidate in ranking.candidates[:5]:
            print(f"{candidate.candidate_name}: {candidate.score}")
        ```
    """

    def __init__(self, config: AnalyzerConfig):
        """Initialize the analyzer with configuration.

        Args:
            config: Analyzer configuration with Anthropic credentials and settings.

        """
        self.config = config
        self._client: anthropic.Anthropic | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        """Lazy-loaded Anthropic client (supports both direct API and Azure endpoints)."""
        if self._client is None:
            if self.config.azure_endpoint:
                self._client = anthropic.Anthropic(
                    api_key=self.config.api_key,
                    base_url=self.config.azure_endpoint,
                    default_headers={"api-key": self.config.api_key},
                )
            else:
                self._client = anthropic.Anthropic(api_key=self.config.api_key)
        return self._client

    def analyze_single(
        self,
        resume: ResumeInput,
        question: str,
        include_text: bool = False,
    ) -> AnalysisResult:
        """Analyze a single resume against a question.

        Args:
            resume: The resume to analyze.
            question: The question/prompt to evaluate against.
            include_text: Whether to include extracted text in result.

        Returns:
            AnalysisResult with score, reason, and status.

        """
        candidate_id = resume.candidate_id or self._generate_id(resume.pdf_bytes)
        candidate_name = resume.candidate_name or self._derive_name(resume.filename)

        try:
            text = self._extract_resume_text(resume)
        except Exception as e:
            logger.warning("Failed to extract text from resume: %s", e)
            return AnalysisResult(
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                score=0,
                reason=f"Failed to read resume file: {e}",
                status=AnalysisStatus.PDF_ERROR,
            )

        if not text.strip():
            return AnalysisResult(
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                score=0,
                reason="No readable text found in resume.",
                status=AnalysisStatus.NO_TEXT,
            )

        if not resume.candidate_name:
            guessed = self._guess_candidate_name(resume, text)
            if guessed:
                candidate_name = guessed

        try:
            score, reason, tokens, cost, confidence_level, answer, rationale = self._score_resume(text, question)
            return AnalysisResult(
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                score=score,
                reason=reason,
                status=AnalysisStatus.SUCCESS,
                tokens_used=tokens,
                cost_usd=cost,
                extracted_text=text if include_text else "",
                confidence_level=confidence_level,
                answer=answer,
                rationale=rationale,
            )
        except Exception as e:
            logger.exception("API error scoring resume")
            return AnalysisResult(
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                score=0,
                reason=f"API error: {e}",
                status=AnalysisStatus.API_ERROR,
            )

    def rank_resumes(
        self,
        resumes: list[ResumeInput],
        question: str,
        include_text: bool = False,
        questions: list[str] | None = None,
    ) -> RankingResult:
        """Rank multiple resumes against a question.

        When *questions* is provided the list is used directly as the set of
        sub-questions (no automatic decomposition).  Otherwise compound
        questions are automatically decomposed into atomic sub-questions.

        Args:
            resumes: List of resumes to analyze.
            question: The question/prompt to evaluate against.
            include_text: Whether to include extracted text in results.
            questions: Optional explicit list of questions (skips decomposition).

        Returns:
            RankingResult with sorted candidates and summary statistics.

        """
        if not resumes:
            return RankingResult(
                question=question,
                candidates=[],
                total_processed=0,
                total_submitted=0,
            )

        sub_questions = questions if questions and len(questions) > 0 else self.decompose_question(question)

        candidates: list[CandidateScore] = []
        errors: list[str] = []
        total_tokens = 0
        total_cost = 0.0

        with ThreadPoolExecutor(max_workers=self.config.max_parallel_requests) as executor:
            # Submit all (resume, sub_question) pairs in parallel
            futures: dict[Any, tuple[ResumeInput, str]] = {}
            for resume in resumes:
                for sq in sub_questions:
                    future = executor.submit(self.analyze_single, resume, sq, include_text)
                    futures[future] = (resume, sq)

            # Collect per-(resume, sub_question) results
            results_by_resume: dict[str, dict[str, AnalysisResult]] = {}
            resume_by_id: dict[str, ResumeInput] = {}
            for future in as_completed(futures):
                resume, sq = futures[future]
                rid = resume.candidate_id or self._generate_id(resume.pdf_bytes)
                resume_by_id[rid] = resume
                results_by_resume.setdefault(rid, {})
                try:
                    result = future.result()
                    results_by_resume[rid][sq] = result
                    total_tokens += result.tokens_used
                    total_cost += result.cost_usd
                    if result.status != AnalysisStatus.SUCCESS:
                        errors.append(f"{result.candidate_name} ({result.candidate_id}): [{sq}] {result.reason}")
                except Exception as e:
                    errors.append(f"{rid}: [{sq}] Unexpected error - {e}")

        # Aggregate per-resume across sub-questions
        for resume in resumes:
            rid = resume.candidate_id or self._generate_id(resume.pdf_bytes)
            sub_results = results_by_resume.get(rid, {})
            sub_score_list: list[SubQuestionScore] = []
            ok_scores: list[int] = []
            first_name = ""
            extracted_text = ""

            for sq in sub_questions:
                sr = sub_results.get(sq)
                if sr is None:
                    sub_score_list.append(
                        SubQuestionScore(
                            question=sq,
                            score=0,
                            reason="Not evaluated",
                            status=AnalysisStatus.API_ERROR,
                        )
                    )
                    continue
                sub_score_list.append(
                    SubQuestionScore(
                        question=sq,
                        score=sr.score,
                        reason=sr.reason,
                        status=sr.status,
                        confidence_level=sr.confidence_level,
                        answer=sr.answer,
                        rationale=sr.rationale,
                    )
                )
                if sr.status == AnalysisStatus.SUCCESS:
                    ok_scores.append(sr.score)
                if not first_name:
                    first_name = sr.candidate_name
                if include_text and sr.extracted_text and not extracted_text:
                    extracted_text = sr.extracted_text

            overall_score = round(sum(ok_scores) / len(ok_scores)) if ok_scores else 0
            overall_status = (
                AnalysisStatus.SUCCESS
                if ok_scores
                else (sub_score_list[0].status if sub_score_list else AnalysisStatus.API_ERROR)
            )
            first_reason = next(
                (s.reason for s in sub_score_list if s.status == AnalysisStatus.SUCCESS),
                sub_score_list[0].reason if sub_score_list else "",
            )
            candidate_name = first_name or self._derive_name(resume.filename)

            candidates.append(
                CandidateScore(
                    candidate_id=rid,
                    candidate_name=candidate_name,
                    score=overall_score,
                    reason=first_reason,
                    status=overall_status,
                    metadata=resume.metadata,
                    extracted_text=extracted_text if include_text else None,
                    sub_scores=sub_score_list,
                )
            )

        candidates.sort(
            key=lambda c: (c.status == AnalysisStatus.SUCCESS, c.score),
            reverse=True,
        )

        total_processed = sum(1 for c in candidates if c.status == AnalysisStatus.SUCCESS)

        return RankingResult(
            question=question,
            candidates=candidates,
            total_processed=total_processed,
            total_submitted=len(resumes),
            sub_questions=sub_questions,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            errors=errors,
        )

    def extract_text(self, pdf_bytes: bytes) -> str:
        """Extract text from a PDF file.

        Args:
            pdf_bytes: Raw PDF file bytes.

        Returns:
            Extracted text from all pages.

        """
        return self._extract_text(pdf_bytes)

    @staticmethod
    def split_pdf_by_pages(pdf_bytes: bytes, pages_per_resume: int) -> list[tuple[bytes, str]]:
        """Split a multi-resume PDF into per-candidate page chunks.

        Args:
            pdf_bytes: The combined PDF file bytes.
            pages_per_resume: Number of consecutive pages that form one resume.

        Returns:
            List of (chunk_bytes, page_range_label) pairs, one per candidate.

        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        chunks: list[tuple[bytes, str]] = []
        try:
            total = doc.page_count
            for start in range(0, total, pages_per_resume):
                end = min(start + pages_per_resume, total) - 1
                chunk = fitz.open()
                chunk.insert_pdf(doc, from_page=start, to_page=end)
                chunks.append((chunk.tobytes(), f"p{start + 1}-{end + 1}"))
                chunk.close()
        finally:
            doc.close()
        return chunks

    _HEADER_CHARS = 500

    @staticmethod
    def extract_toc_candidate_names(pdf_bytes: bytes, max_toc_pages: int = 15) -> list[str]:
        """Read candidate names from Table of Contents pages at the start of batch PDFs.

        Typical layout: numbered rows like ``1. Jane Doe`` under a *Candidate Name* column.
        Names are returned in TOC order (1, 2, 3, …) so they align with resume chunks
        after TOC pages are dropped during splitting.

        Returns an empty list if no TOC pattern is found (caller falls back to heuristics).
        """
        if not pdf_bytes or not pdf_bytes.startswith(b"%PDF-"):
            return []

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            n_pages = min(doc.page_count, max_toc_pages)
            if n_pages == 0:
                return []

            combined: list[str] = []
            toc_like = False
            for pi in range(n_pages):
                text = doc.load_page(pi).get_text("text") or ""
                low = text.lower()
                if any(
                    phrase in low
                    for phrase in (
                        "table of contents",
                        "candidate name",
                        "table of content",
                    )
                ):
                    toc_like = True
                combined.extend([ln.strip() for ln in text.splitlines() if ln.strip()])

            if not toc_like:
                # Still try early pages for numbered lists (some TOC omit the title phrase)
                early = "\n".join((doc.load_page(i).get_text("text") or "") for i in range(min(3, doc.page_count)))
                if not re.search(r"^\s*\d+\s*[\.\)]\s+[A-Za-z]", early, re.MULTILINE):
                    return []

            entries: list[tuple[int, str]] = []
            seen_nums: set[int] = set()

            for line in combined:
                low = line.lower()
                if low in ("candidate name", "candidate id", "attachments", "table of contents"):
                    continue
                if re.match(r"^e\d{5,}$", line, re.I):
                    continue

                m = re.match(
                    r"^\s*(\d{1,4})\s*[\.\)\u2013\-]\s*(.+?)\s*$",
                    line,
                )
                if not m and "\t" in line:
                    parts = [p.strip() for p in line.split("\t") if p.strip()]
                    if len(parts) >= 2 and parts[0].isdigit():
                        line = f"{parts[0]}. {parts[1]}"
                        m = re.match(
                            r"^\s*(\d{1,4})\s*[\.\)\u2013\-]\s*(.+?)\s*$",
                            line,
                        )
                if not m:
                    continue
                num = int(m.group(1))
                if num in seen_nums or num > 5000:
                    continue
                raw_name = m.group(2).strip()
                raw_name = re.split(r"\s{2,}", raw_name)[0].strip()
                raw_name = raw_name.rstrip(".,;")
                if not raw_name or len(raw_name) > 120:
                    continue
                if re.match(r"^e\d{5,}$", raw_name, re.I):
                    continue
                if sum(1 for c in raw_name if c.isdigit()) > len(raw_name) * 0.4:
                    continue
                if not any(c.isalpha() for c in raw_name):
                    continue
                words = raw_name.split()
                if len(words) < 2 or len(words) > 10:
                    continue

                entries.append((num, raw_name))
                seen_nums.add(num)

            if not entries:
                return []

            entries.sort(key=lambda x: x[0])
            return [name for _, name in entries]
        finally:
            doc.close()

    @staticmethod
    def split_pdf_into_candidates(pdf_bytes: bytes) -> list[tuple[bytes, str]]:
        """Auto-detect candidate boundaries in a multi-resume PDF.

        Groups consecutive pages that share the same contact information
        (email / phone number).  Only the top ~500 characters of each page
        are checked for contact signals so that references sections and
        recommendation letters don't trigger false boundaries.  Pages
        without any contact info are attached to the preceding candidate.

        Groups whose pages contain zero contact info anywhere (e.g. table-
        of-contents pages) are silently dropped from the output.

        Args:
            pdf_bytes: The combined PDF file bytes.

        Returns:
            List of *(chunk_bytes, page_range_label)* pairs, one per
            detected candidate.  A single-candidate PDF returns a
            one-element list containing the original bytes unchanged.

        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total = doc.page_count

        if total == 0:
            doc.close()
            return []

        if total == 1:
            doc.close()
            return [(pdf_bytes, "p1")]

        try:
            page_contacts: list[set[str]] = []
            for i in range(total):
                text = doc.load_page(i).get_text("text") or ""
                header = text[: ResumeAnalyzer._HEADER_CHARS]
                page_contacts.append(_extract_contact_signals(header))

            groups: list[list[int]] = [[0]]
            current_contacts: set[str] = set(page_contacts[0])

            for i in range(1, total):
                contacts = page_contacts[i]

                if not contacts:
                    groups[-1].append(i)
                elif contacts & current_contacts:
                    groups[-1].append(i)
                    current_contacts |= contacts
                else:
                    groups.append([i])
                    current_contacts = set(contacts)

            # Drop groups that have no contact info at all (TOC / index pages)
            resume_groups = [g for g in groups if any(page_contacts[pg] for pg in g)]
            if not resume_groups:
                resume_groups = groups

            chunks: list[tuple[bytes, str]] = []
            for group in resume_groups:
                if len(group) == total:
                    chunks.append((pdf_bytes, f"p1-{total}"))
                else:
                    chunk_doc = fitz.open()
                    chunk_doc.insert_pdf(doc, from_page=group[0], to_page=group[-1])
                    label = f"p{group[0] + 1}" if len(group) == 1 else f"p{group[0] + 1}-{group[-1] + 1}"
                    chunks.append((chunk_doc.tobytes(), label))
                    chunk_doc.close()

            return chunks
        finally:
            doc.close()

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """Remove markdown code fences that LLMs sometimes wrap around JSON."""
        text = text.strip()
        if text.startswith("```"):
            first_nl = text.find("\n")
            text = text[first_nl + 1 :] if first_nl != -1 else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()

    def decompose_question(self, question: str) -> list[str]:
        """Break a compound question into atomic sub-questions using the LLM.

        If the question is already atomic, returns a single-element list.
        API/connection errors are raised so the caller can display them.

        Args:
            question: The user's prompt which may contain multiple requirements.

        Returns:
            List of independent, atomic sub-questions.

        Raises:
            Exception: If the LLM API call fails (auth, network, etc.).

        """
        system_prompt = (
            "You decompose compound questions into independent, atomic "
            "sub-questions for evaluating resumes. Given a question that may "
            "contain multiple requirements, return a JSON array of individual "
            "questions.\n"
            "Rules:\n"
            "- Each sub-question must be self-contained and independently "
            "evaluable.\n"
            "- Do NOT split closely related qualifiers (e.g. '5 years of "
            "Python' stays as one question).\n"
            "- If the question is already atomic, return a single-element "
            "array.\n"
            "- Return ONLY a valid JSON array of strings. No markdown, no "
            "code fences, no explanation — just the array."
        )
        response = self.client.messages.create(
            model=self.config.model,
            system=system_prompt,
            messages=[{"role": "user", "content": question}],
            max_tokens=300,
        )
        content = (response.content[0].text if response.content else "").strip()
        content = self._strip_code_fences(content)
        try:
            sub_questions = json.loads(content)
            if isinstance(sub_questions, list) and sub_questions and all(isinstance(q, str) for q in sub_questions):
                return sub_questions
        except (json.JSONDecodeError, TypeError, ValueError):
            logger.warning("Could not parse decomposition response: %s", content[:200])
        return [question]

    def _extract_resume_text(self, resume: ResumeInput) -> str:
        """Extract text from either PDF bytes or plain-text bytes."""
        content_kind = str(resume.metadata.get("_content_kind", "")).lower()
        if content_kind == "text":
            return self._decode_text_bytes(resume.pdf_bytes)
        if content_kind == "pdf":
            return self._extract_text(resume.pdf_bytes)
        if self._looks_like_text_bytes(resume.pdf_bytes):
            return self._decode_text_bytes(resume.pdf_bytes)
        return self._extract_text(resume.pdf_bytes)

    @staticmethod
    def _decode_text_bytes(content: bytes) -> str:
        """Decode UTF-8 text bytes, tolerating minor encoding issues."""
        return content.decode("utf-8", errors="ignore").strip()

    @staticmethod
    def _looks_like_text_bytes(content: bytes) -> bool:
        """Heuristic for deciding whether bytes are plain text."""
        if not content:
            return False
        if content.startswith(b"%PDF-"):
            return False
        sample = content[:4096]
        if b"\x00" in sample:
            return False
        try:
            decoded = sample.decode("utf-8")
        except UnicodeDecodeError:
            return False
        printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\n\r\t")
        return printable / max(len(decoded), 1) >= 0.9

    def _extract_text(self, pdf_bytes: bytes) -> str:
        """Internal method to extract text from PDF."""
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pdfplumber_doc: pdfplumber.PDF | None = None
        parts: list[str] = []

        try:
            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                text = page.get_text("text") or ""

                # Fallback to pdfplumber if text is sparse
                if len(text.strip()) < 50:
                    if pdfplumber_doc is None:
                        pdfplumber_doc = pdfplumber.open(io.BytesIO(pdf_bytes))
                    alt = pdfplumber_doc.pages[page_index].extract_text() or ""
                    if len(alt.strip()) > len(text.strip()):
                        text = alt

                text = text.strip()
                if text:
                    parts.append(text)

            return "\n\n".join(parts).strip()
        finally:
            if pdfplumber_doc is not None:
                pdfplumber_doc.close()
            doc.close()

    def _score_resume(self, resume_text: str, question: str) -> tuple[int, str, int, float, str, str, str]:
        """Score a resume against a question using the LLM.

        Returns:
            Tuple of (score, reason, total_tokens, cost_usd,
            confidence_level, answer, rationale)

        """
        text_for_prompt = resume_text
        if self.config.max_text_chars is not None and self.config.max_text_chars > 0:
            text_for_prompt = resume_text[: self.config.max_text_chars]

        system_prompt = (
            "You are a precision document analyst. You evaluate whether a "
            "document satisfies a specific question with evidence-based "
            "rigor.\n\n"
            "Respond ONLY in valid JSON with these keys:\n"
            '- "score": integer 0-10 (10 = fully satisfies, '
            "0 = not at all)\n"
            '- "confidence_level": exactly one of "High", "Medium", '
            'or "Low"\n'
            "  - High: Clear, unambiguous evidence found directly in "
            "the text\n"
            "  - Medium: Some evidence found but not fully conclusive\n"
            "  - Low: Little or no direct evidence; answer is largely "
            "inferred\n"
            '- "answer": A concise, direct answer to the question '
            "(1-3 sentences)\n"
            '- "rationale": ONLY verbatim excerpts from the document, each wrapped '
            'in double quotes. Example: "Python" "5 years experience with SQL". '
            "Use the document's exact wording — no paraphrase or summary outside "
            "the quoted spans. If multiple snippets, separate with a space between "
            "quoted strings. If nothing in the document applies, use exactly: "
            '"No relevant text found in the document."\n\n'
            "Rules:\n"
            "- Be precise and evidence-based.\n"
            "- Only cite text that actually appears in the document.\n"
            "- Never fabricate or paraphrase quotes - use exact wording.\n"
            "- If confidence_level is High, score must be 7-10 or 0-3.\n"
            "- If confidence_level is Low, score must be 3-7.\n"
            "- The rationale must reference specific text from the "
            "document."
        )
        user_content = f"Question:\n{question}\n\nDocument:\n{text_for_prompt}"

        models = [self.config.model, *self.config.fallback_models]
        last_error = None

        for model in models:
            for attempt in range(self.config.retry_attempts):
                try:
                    response = self.client.messages.create(
                        model=model,
                        system=system_prompt,
                        messages=[{"role": "user", "content": user_content}],
                        max_tokens=800,
                    )

                    usage = response.usage
                    input_tokens = usage.input_tokens
                    output_tokens = usage.output_tokens
                    total_tokens = input_tokens + output_tokens

                    cost = self._calculate_cost(model, input_tokens, output_tokens)

                    message_content = response.content[0].text if response.content else ""
                    content = message_content.strip()
                    score, reason, confidence_level, answer, rationale = self._parse_score_response(content)

                    return (
                        score,
                        reason,
                        total_tokens,
                        cost,
                        confidence_level,
                        answer,
                        rationale,
                    )

                except Exception as e:
                    last_error = e
                    if self._is_rate_limit_error(e) and attempt < self.config.retry_attempts - 1:
                        import time

                        time.sleep(2**attempt)
                        continue
                    break

        raise last_error or Exception("All models failed")

    def _parse_score_response(self, content: str) -> tuple[int, str, str, str, str]:
        """Parse the LLM JSON response to extract scoring fields.

        Returns:
            Tuple of (score, reason, confidence_level, answer, rationale)

        """
        score = 0
        reason = ""
        confidence_level = "Low"
        answer = ""
        rationale = ""

        content = self._strip_code_fences(content)

        try:
            data = json.loads(content)
            score = int(data.get("score", 0))
            confidence_level = str(data.get("confidence_level", "Low")).strip()
            if confidence_level not in ("High", "Medium", "Low"):
                confidence_level = "Medium"
            answer = str(data.get("answer", "")).strip()
            rationale = str(data.get("rationale", "")).strip()
            reason = answer[:140] if answer else rationale[:140]

            if confidence_level == "High":
                if 3 < score < 7:
                    confidence_level = "Medium"
            elif confidence_level == "Low":
                score = max(3, min(7, score))

        except (json.JSONDecodeError, TypeError, ValueError):
            match = re.search(r'"?score"?\s*[:=]\s*(\d+)', content, re.I)
            if match:
                score = int(match.group(1))
            reason = content[:140]
            answer = content[:200]

        score = max(0, min(10, score))
        return score, reason, confidence_level, answer, rationale

    def _calculate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost based on model pricing."""
        key = model.strip().lower()
        prices = PRICE_TABLE.get(key, {})

        prompt_price = prices.get("prompt_per_1k", 0)
        completion_price = prices.get("completion_per_1k", 0)

        return (prompt_tokens / 1000.0) * prompt_price + (completion_tokens / 1000.0) * completion_price

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        """Check if an exception is a rate limit error."""
        if isinstance(exc, anthropic.RateLimitError):
            return True
        status_code = getattr(exc, "status_code", None)
        text = str(exc).lower()
        return status_code == 429 or "rate limit" in text or "429" in text

    def _generate_id(self, pdf_bytes: bytes) -> str:
        """Generate a unique ID from PDF content."""
        hash_hex = hashlib.sha256(pdf_bytes).hexdigest()[:10]
        return f"RESUME-{hash_hex.upper()}"

    def _extract_first_page_text(self, resume: ResumeInput) -> str:
        """Text from page 1 only — header/name usually lives here even if PDF order is odd."""
        if resume.metadata.get("_content_kind") == "text":
            return ""
        raw = resume.pdf_bytes
        if not raw or not raw.startswith(b"%PDF-"):
            return ""
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            try:
                if doc.page_count == 0:
                    return ""
                return (doc.load_page(0).get_text("text") or "").strip()
            finally:
                doc.close()
        except Exception:
            return ""

    def _guess_candidate_name(self, resume: ResumeInput, full_text: str) -> str | None:
        """Infer display name from resume text (replaces 'Candidate N' filenames)."""
        head = self._extract_first_page_text(resume)
        for blob in (head, full_text):
            if not blob:
                continue
            name = self._guess_name_from_resume_text(blob)
            if name:
                return name
        return None

    def _guess_name_from_resume_text(self, text: str) -> str | None:
        """Best-effort name using line-above-email, same-line email, and scored lines."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return None

        # 1) Line immediately above the first line that contains an email
        for i, line in enumerate(lines):
            if "@" not in line:
                continue
            if i > 0:
                prev = lines[i - 1].split("|")[0].strip()
                if self._score_line_as_name(prev, i - 1) >= 3.5:
                    return prev.strip(".,;")
            em = _EMAIL_RE.search(line)
            if em and em.start() > 0:
                before = line[: em.start()].strip()
                if self._score_line_as_name(before, i) >= 3.5:
                    return before.strip(".,;")

        # 2) Best-scoring line in header region (names often not on visual line 1 in PDF extract)
        best_line: str | None = None
        best = 0.0
        for i, raw in enumerate(lines[:80]):
            line = raw.split("|")[0].strip()
            sc = self._score_line_as_name(line, i)
            if sc > best:
                best = sc
                best_line = line
        if best_line and best >= 3.5:
            return best_line.strip(".,;")

        return None

    _TITLE_WORDS = frozenset({
        "engineer",
        "scientist",
        "developer",
        "manager",
        "analyst",
        "intern",
        "student",
        "researcher",
        "assistant",
        "director",
        "specialist",
        "consultant",
        "lead",
        "architect",
        "resume",
        "curriculum",
        "vitae",
    })

    def _score_line_as_name(self, line: str, line_index: int) -> float:
        """Higher = more likely a person name (not job title / section header)."""
        if len(line) < 3 or len(line) > 110:
            return 0.0
        if re.match(r"^Candidate\s*\d+\s*$", line, re.I):
            return 0.0
        low = line.lower()
        if "http" in low or "www." in low or "linkedin.com" in low:
            return 0.0
        if "@" in line:
            return 0.0
        digit_ratio = sum(1 for c in line if c.isdigit()) / max(len(line), 1)
        if digit_ratio > 0.22:
            return 0.0

        words = line.replace(",", " ").split()
        words = [w for w in words if w]
        if len(words) < 2 or len(words) > 8:
            return 0.0

        if line.isupper() and len(line) > 45:
            return 0.0
        if line.isupper() and any(
            x in low
            for x in (
                "experience",
                "education",
                "skills",
                "summary",
                "publications",
                "references",
                "employment",
                "projects",
            )
        ):
            return 0.0

        score = 0.0
        if 2 <= len(words) <= 5:
            score += 3.0
        if len(line) <= 55:
            score += 1.0
        if line_index <= 3:
            score += 2.0
        elif line_index <= 8:
            score += 1.0
        if line.isupper() and len(line) <= 38:
            score += 2.5

        if not all(self._word_looks_like_name_part(w) for w in words):
            return 0.0

        for w in words:
            wl = w.lower().strip(".,;:")
            if wl in self._TITLE_WORDS:
                score -= 3.0
        return score

    @staticmethod
    def _word_looks_like_name_part(w: str) -> bool:
        w = w.strip(".,;:")
        if not w or len(w) > 38:
            return False
        if w.upper() in ("PHD", "MD", "MBA", "MS", "BS", "BA", "JR", "SR", "II", "III"):
            return False
        return bool(re.match(r"^[A-Za-zÀ-ÿ''\-\.]+$", w))

    def _derive_name(self, filename: str | None) -> str:
        """Derive candidate name from filename."""
        if not filename:
            return "Unknown Candidate"
        name = Path(filename).stem
        name = re.sub(r"[_\-]+", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        return name or "Unknown Candidate"
