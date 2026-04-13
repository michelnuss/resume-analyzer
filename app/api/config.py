"""Environment-based configuration builder for the resume analyzer."""

import os

try:
    from app.resume_analyzer_core import AnalyzerConfig
except ImportError:
    from resume_analyzer_core import AnalyzerConfig


def _parse_int_env(var_name: str, default: int) -> int:
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_optional_int_env(var_name: str) -> int | None:
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_fallback_models() -> list[str]:
    raw = os.getenv("ANTHROPIC_FALLBACK_MODELS", "").strip()
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_config() -> AnalyzerConfig:
    # Check for Azure endpoint (takes priority over direct API key)
    azure_endpoint = os.getenv("AZURE_ENDPOINT", "").strip()
    azure_api_key = os.getenv("AZURE_API_KEY", "").strip()

    # Fall back to direct Anthropic API key if Azure is not configured
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    # Determine which API key to use
    if azure_endpoint:
        if not azure_api_key:
            raise ValueError("AZURE_ENDPOINT is set but AZURE_API_KEY is missing")
        api_key = azure_api_key
    else:
        if not anthropic_api_key:
            raise ValueError("Missing required environment variable: ANTHROPIC_API_KEY or AZURE_ENDPOINT/AZURE_API_KEY")
        api_key = anthropic_api_key

    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6").strip()

    return AnalyzerConfig(
        api_key=api_key,
        model=model,
        azure_endpoint=azure_endpoint if azure_endpoint else None,
        fallback_models=_parse_fallback_models(),
        max_parallel_requests=_parse_int_env("LLM_MAX_PARALLEL_REQUESTS", 8),
        retry_attempts=_parse_int_env("LLM_RATE_LIMIT_RETRY_ATTEMPTS", 3),
        max_text_chars=_parse_optional_int_env("LLM_MAX_TEXT_CHARS"),
    )
