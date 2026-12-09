"""Deterministic post-generation guardrails for Weightless answers.

Every answer is cleaned of reasoning blocks and markdown fences before a
task-specific check runs. The checks are shape and safety checks, not proofs
of correctness.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

TASKS = ("cli_helper", "json_formatter", "regex_builder")

THINK_RE = re.compile(
    r"\s*<(think|thinking)>.*?</\1>\s*", re.DOTALL | re.IGNORECASE
)
UNCLOSED_THINK_RE = re.compile(r"\s*<(think|thinking)>.*\Z", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\n(.*?)\n?```$", re.DOTALL)

ALLOWED_FIRST_TOKENS = frozenset(
    {
        "find", "ps", "tar", "grep", "rg", "awk", "sed", "curl", "jq", "rsync",
        "ss", "lsof", "du", "df", "head", "tail", "sort", "uniq", "xargs",
        "chmod", "mkdir", "git",
    }
)
BLOCKED_SUBSTRINGS = (
    "rm -rf /",
    "rm -rf /*",
    "mkfs.",
    "dd if=/dev/zero of=/dev/",
    ":(){ :|:& };:",
    "> /dev/sda",
)
CHAIN_MARKERS = (";", "&&", "||", "`", "$(")

JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "int": int,
    "float": (int, float),
    "bool": bool,
    "list": list,
    "dict": dict,
    "null": type(None),
}


class GuardrailError(ValueError):
    """Raised when a model answer fails a deterministic check."""


def strip_reasoning(text: str) -> str:
    """Remove think blocks (closed or unclosed) and markdown fences."""
    text = THINK_RE.sub("", text)
    text = UNCLOSED_THINK_RE.sub("", text).strip()
    fence = FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    else:
        text = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("```")
        ).strip()
    return text.strip("`").strip()


def check_cli(answer: str) -> str | None:
    """Safe single command: allow-listed first token, no chaining or bombs."""
    if not answer:
        return "empty_response"
    lowered = answer.casefold()
    for blocked in BLOCKED_SUBSTRINGS:
        if blocked.casefold() in lowered:
            return f"blocked_substring:{blocked}"
    for marker in CHAIN_MARKERS:
        if marker in answer:
            return f"shell_chaining:{marker}"
    first = answer.split(maxsplit=1)[0].casefold()
    if first not in ALLOWED_FIRST_TOKENS:
        return "disallowed_first_token"
    return None


def check_json(answer: str, schema: dict[str, str] | None = None) -> str | None:
    """Strictly parse one JSON object and check declared key types."""
    try:
        payload = json.loads(answer)
    except ValueError:
        return "invalid_json"
    if not isinstance(payload, dict):
        return "json_not_object"
    for key, expected in (schema or {}).items():
        if key not in payload:
            return f"missing_key:{key}"
        declared = JSON_TYPES.get(expected)
        if declared is None:
            continue
        value = payload[key]
        if not isinstance(value, declared) or (
            expected != "bool" and isinstance(value, bool)
        ):
            return f"wrong_type:{key}"
    return None


def check_regex(
    answer: str,
    positive: Iterable[str] = (),
    negative: Iterable[str] = (),
) -> str | None:
    """Compile the pattern, reject backtracking bombs, check samples."""
    if not answer:
        return "empty_response"
    for shape in (r"(.*)+", r"(.+)+"):
        if shape in answer:
            return f"blocked_pattern:{shape}"
    try:
        pattern = re.compile(answer)
    except re.error:
        return "invalid_regex"
    for sample in positive:
        if not pattern.search(sample):
            return f"positive_sample_failed:{sample}"
    for sample in negative:
        if pattern.search(sample):
            return f"negative_sample_matched:{sample}"
    return None


def validate(
    task: str,
    answer: str,
    *,
    schema: dict[str, str] | None = None,
    positive: Iterable[str] = (),
    negative: Iterable[str] = (),
) -> None:
    """Run the task's guardrail, raising GuardrailError with the reason."""
    if task == "cli_helper":
        reason = check_cli(answer)
    elif task == "json_formatter":
        reason = check_json(answer, schema)
    elif task == "regex_builder":
        reason = check_regex(answer, positive, negative)
    else:
        raise ValueError(f"unknown task: {task}")
    if reason is not None:
        raise GuardrailError(reason)
