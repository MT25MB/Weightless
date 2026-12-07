"""Tests for the shared student prompt format."""

from __future__ import annotations

from weightless.prompts import STUDENT_PROMPT_TEMPLATE, format_student_prompt


def test_format_student_prompt_matches_the_training_shape():
    assert format_student_prompt("list files") == "Request: list files\nCommand: "
    assert "{prompt}" in STUDENT_PROMPT_TEMPLATE
