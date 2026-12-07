"""Prompt formatting shared by student training, inference and evaluation.

The student is trained on a fixed wrapper, so serving or evaluating it with a
different prompt shape silently degrades every answer.
"""

from __future__ import annotations

STUDENT_PROMPT_TEMPLATE = "Request: {prompt}\nCommand: "


def format_student_prompt(prompt: str) -> str:
    """Wrap a request exactly as the student saw it during training."""
    return STUDENT_PROMPT_TEMPLATE.format(prompt=prompt)
