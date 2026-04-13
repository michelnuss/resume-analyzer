# Resume Analyzer

Score, compare, and rank resumes against hiring questions with a Streamlit UI and a FastAPI backend powered by Claude.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Anthropic](https://img.shields.io/badge/LLM-Claude-111111)

## What It Does

This project helps recruiters and hiring teams evaluate resumes at scale.

- Upload one resume, a folder of resumes, or a batch PDF that contains many resumes.
- Ask a simple or compound question such as `Does this candidate know Python and SQL?`.
- Automatically split compound questions into smaller checks.
- Score every candidate, rank the results, and show evidence-backed reasoning.
- Run everything through either a Streamlit interface or a REST API.

```mermaid
flowchart LR
    A[Resume files] --> B[PDF parsing and candidate splitting]
    B --> C[Question decomposition]
    C --> D[Claude scoring]
    D --> E[Ranked candidates with evidence]
```

## Highlights

- Batch PDF support with contact-info-based splitting
- Table-of-contents name extraction when available
- Compound-question decomposition into sub-scores
- Streamlit dashboard for quick review
- FastAPI endpoints for automation and integrations
- Optional `POST /run` compatibility mode in `api.main_sdk`

## Quick Start

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add environment variables

Copy `.env.example` to `.env` and fill in one provider:

```bash
cp .env.example .env
```

| Variable | Required | Description |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | Yes, unless using Azure | Direct Anthropic API key |
| `AZURE_ENDPOINT` | Yes, if using Azure | Azure-hosted Anthropic endpoint |
| `AZURE_API_KEY` | Yes, if using Azure | Azure API key |
| `ANTHROPIC_MODEL` | No | Default: `claude-sonnet-4-6` |
| `ANTHROPIC_FALLBACK_MODELS` | No | Comma-separated fallback model IDs |
| `LLM_MAX_PARALLEL_REQUESTS` | No | Maximum concurrent scoring requests |
| `LLM_RATE_LIMIT_RETRY_ATTEMPTS` | No | Retry count for rate-limited calls |
| `LLM_MAX_TEXT_CHARS` | No | Optional cap on extracted text sent to the model |

If you plan to use `azure://` file URIs, also set:

- `AZURE_STORAGE_ACCOUNT_URL`
- `AZURE_STORAGE_SAS_TOKEN`

## Run the App

### Streamlit UI

```bash
python3 -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

### FastAPI backend

```bash
cd app
python3 -m uvicorn api.main:app --host 127.0.0.1 --port 7071
```

Available routes:

- `GET /` redirects to Swagger UI
- `GET /docs` opens interactive API docs
- `GET /api/health` returns a health check
- `POST /api/analyze` accepts multipart resume uploads
- `POST /run` is available from `api.main_sdk` for SDK-style payloads

## Example Request

```bash
curl -s -X POST "http://127.0.0.1:7071/api/analyze" \
  -F "files=@/path/to/resumes.pdf" \
  -F "question=Does the candidate know Python and SQL?" \
  -F "maxResumes=5" \
  -F "includeText=false" \
| python3 -m json.tool
```

Example response shape:

- `result.subQuestions` contains the decomposed checks
- `result.candidates` contains ranked candidates
- `candidate.subScores` contains per-question scoring details
- `result.totalDetected` shows how many resumes were found before any limit was applied

## Project Layout

```text
streamlit_app.py
requirements.txt
app/
  api/
    main.py
    main_sdk.py
    res_app.py
    streamlit_routes.py
  resume_analyzer_core/
tests/
```

## Notes

- `api.main_sdk` supports the same `POST /run` contract even when the optional SDK package is not installed.
- The public version of this repository does not include private deployment credentials or organization-specific infrastructure wiring.
