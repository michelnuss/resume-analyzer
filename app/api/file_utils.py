"""File I/O utilities - Azure Blob download and text-vs-PDF detection."""

import os
from typing import cast
from urllib.parse import unquote, urlparse

TEXT_FILE_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".log",
    ".ini",
    ".cfg",
    ".conf",
    ".rtf",
}


def _parse_int_env(var_name: str, default: int) -> int:
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _split_blob_path(path: str) -> tuple[str, str]:
    cleaned = unquote(str(path or "")).lstrip("/")
    if not cleaned or "/" not in cleaned:
        raise ValueError("Azure Blob URI must include container and blob path")
    container_name, blob_name = cleaned.split("/", 1)
    if not container_name or not blob_name:
        raise ValueError("Azure Blob URI must include container and blob path")
    return container_name, blob_name


def _normalize_sas_token(token: str) -> str:
    return str(token or "").strip().lstrip("?")


def _download_azure_blob_bytes(uri: str, timeout_seconds: int) -> bytes:
    try:
        from azure.storage.blob import BlobServiceClient
    except ImportError as exc:
        raise ValueError("Azure Blob support requires 'azure-storage-blob'") from exc

    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()
    account_url = os.getenv("AZURE_STORAGE_ACCOUNT_URL", "").strip()
    sas_token = _normalize_sas_token(os.getenv("AZURE_STORAGE_SAS_TOKEN", ""))
    uri_sas_token = _normalize_sas_token(parsed.query)

    if scheme != "azure":
        raise ValueError("Unsupported URI scheme. Use azure://<container>/<blob-path>")

    if parsed.netloc:
        container_name = parsed.netloc
        blob_name = unquote(str(parsed.path or "")).lstrip("/")
        if not blob_name:
            raise ValueError("Azure Blob URI must include a blob path")
    else:
        container_name, blob_name = _split_blob_path(parsed.path)

    if not account_url:
        raise ValueError("For azure:// URIs, set AZURE_STORAGE_ACCOUNT_URL")

    credential: object
    if uri_sas_token:
        credential = uri_sas_token
    elif sas_token:
        credential = sas_token
    else:
        raise ValueError(
            "Missing SAS token for Azure Blob access. Set AZURE_STORAGE_SAS_TOKEN or provide SAS in file.uri."
        )
    service_client = BlobServiceClient(
        account_url=account_url,
        credential=credential,
    )
    blob_client = service_client.get_blob_client(
        container=container_name,
        blob=blob_name,
    )
    try:
        return cast("bytes", blob_client.download_blob(timeout=timeout_seconds).readall())
    except Exception as exc:
        raise ValueError(f"Failed to download Azure Blob file: {exc}") from exc


def read_file_bytes_from_uri(uri: str) -> bytes:
    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()
    timeout_seconds = max(_parse_int_env("FILE_READ_TIMEOUT_SECONDS", 60), 1)

    # Local file support for development/testing only — production uses azure://
    if scheme == "file":
        local_path = unquote(parsed.path)
        with open(local_path, "rb") as f:
            return f.read()

    if scheme != "azure":
        raise ValueError("Unsupported URI scheme. Use azure://<container>/<blob-path>")

    return _download_azure_blob_bytes(uri, timeout_seconds)


def _looks_like_text_bytes(content: bytes) -> bool:
    if not content:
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


def is_text_upload(
    filename: str | None,
    content_type: str | None,
    content: bytes,
) -> bool:
    if content.startswith(b"%PDF-"):
        return False

    normalized_type = str(content_type or "").strip().lower()
    if normalized_type.startswith("text/"):
        return True
    if normalized_type in {
        "application/json",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
    }:
        return True

    extension = os.path.splitext(str(filename or ""))[1].lower()
    if extension in TEXT_FILE_EXTENSIONS:
        return True

    return _looks_like_text_bytes(content)
