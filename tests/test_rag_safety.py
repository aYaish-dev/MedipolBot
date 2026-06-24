from __future__ import annotations

from medipolbot.rag import expanded_query_terms, focused_excerpt, is_private_credential_question


def test_private_password_question_is_detected() -> None:
    assert is_private_credential_question("What is my personal MEBIS password?")


def test_general_account_question_is_not_private_credential_request() -> None:
    assert not is_private_credential_question("Where can students find MEBIS announcements?")


def test_fee_query_expands_to_turkish_source_terms() -> None:
    terms = set(expanded_query_terms("Where can candidates inspect quotas and fee information?"))

    assert "kontenjanlar" in terms
    assert "ücretler" in terms


def test_focused_excerpt_finds_graduation_ects_sentence() -> None:
    text = (
        "Program Information\nLesson Plan - ECTS Credits\n"
        "Graduation Requirements\n"
        "Students must successfully finish all courses, taking at least 360 ECTS have a right to receive a diploma."
    )

    excerpt = focused_excerpt("How many ECTS credits are required for the School of Medicine diploma?", text, max_chars=180)

    assert "360 ECTS" in excerpt
