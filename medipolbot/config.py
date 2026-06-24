from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_OLLAMA_MODEL = "mistral:latest"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class AppConfig:
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_device: str | None = None
    top_k: int = DEFAULT_TOP_K
    ollama_base_url: str | None = None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def get_config() -> AppConfig:
    return AppConfig(
        ollama_model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        embedding_device=_blank_to_none(os.getenv("EMBEDDING_DEVICE")),
        top_k=_env_int("TOP_K", DEFAULT_TOP_K),
        ollama_base_url=_blank_to_none(os.getenv("OLLAMA_BASE_URL")),
    )
