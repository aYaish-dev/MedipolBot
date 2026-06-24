from __future__ import annotations

from pathlib import Path

import pytest

from medipolbot.sources import load_sources


def test_load_sources(tmp_path: Path) -> None:
    source_file = tmp_path / "sources.yaml"
    source_file.write_text(
        """
sources:
  - id: sample
    title: Sample Source
    url: https://example.com
    type: web
    language: en
    category: sample
""",
        encoding="utf-8",
    )

    sources = load_sources(source_file)

    assert len(sources) == 1
    assert sources[0].id == "sample"
    assert sources[0].type == "web"


def test_duplicate_source_ids_fail(tmp_path: Path) -> None:
    source_file = tmp_path / "sources.yaml"
    source_file.write_text(
        """
sources:
  - id: same
    title: First
    url: https://example.com/1
    type: web
    language: en
    category: sample
  - id: same
    title: Second
    url: https://example.com/2
    type: web
    language: en
    category: sample
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate source IDs"):
        load_sources(source_file)
