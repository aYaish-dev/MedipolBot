from __future__ import annotations

from medipolbot.ingest import approx_token_count, normalize_text


def test_normalize_text_collapses_spaces_and_newlines() -> None:
    assert normalize_text("A   B\n\n\nC") == "A B\n\nC"


def test_normalize_text_handles_carriage_returns() -> None:
    assert normalize_text("A\r\nB\rC") == "A\nB\nC"


def test_approx_token_count_handles_empty_text() -> None:
    assert approx_token_count("") == 0
    assert approx_token_count("one two three") >= 3
