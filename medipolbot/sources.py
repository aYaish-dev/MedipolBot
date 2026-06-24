from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_TYPES = {"web", "pdf"}


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    url: str
    type: str
    language: str
    category: str


def load_sources(path: str | Path) -> list[Source]:
    source_path = Path(path)
    payload = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    rows = payload.get("sources", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"{source_path} must contain a list of sources.")

    sources = [_source_from_dict(row, source_path) for row in rows]
    _validate_unique_ids(sources, source_path)
    return sources


def _source_from_dict(row: Any, source_path: Path) -> Source:
    if not isinstance(row, dict):
        raise ValueError(f"Invalid source entry in {source_path}: {row!r}")

    required = ["id", "title", "url", "type", "language", "category"]
    missing = [key for key in required if not row.get(key)]
    if missing:
        raise ValueError(f"Source entry is missing {missing}: {row!r}")

    source_type = str(row["type"]).strip().lower()
    if source_type not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported source type {source_type!r} in {source_path}.")

    return Source(
        id=str(row["id"]).strip(),
        title=str(row["title"]).strip(),
        url=str(row["url"]).strip(),
        type=source_type,
        language=str(row["language"]).strip().lower(),
        category=str(row["category"]).strip(),
    )


def _validate_unique_ids(sources: list[Source], source_path: Path) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for source in sources:
        if source.id in seen:
            duplicates.add(source.id)
        seen.add(source.id)
    if duplicates:
        raise ValueError(f"Duplicate source IDs in {source_path}: {sorted(duplicates)}")
