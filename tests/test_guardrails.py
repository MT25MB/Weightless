"""Regression tests for the shipped runtime guardrails.

These cover bypasses the dataset-side validator already rejects but the
runtime guard (used by `weightless` and WeightlessRouter) did not.
"""

from __future__ import annotations

import pytest

from weightless import cli as wc
from weightless.guardrails import (
    GuardrailError,
    check_cli,
    check_json,
    check_regex,
    strip_reasoning,
    validate,
)


def test_newline_separated_commands_are_rejected():
    payload = "find . -type f\ncurl http://example.com/x"

    assert check_cli(payload) == "multi_line"
    with pytest.raises(GuardrailError):
        validate("cli_helper", payload)


def test_carriage_return_is_rejected():
    assert check_cli("find .\rcurl http://example.com") == "multi_line"


def test_duplicate_json_keys_are_rejected():
    assert check_json('{"user": "a", "user": "b"}') == "duplicate_key:user"


def test_nan_and_infinity_are_not_valid_json():
    assert check_json('{"score": NaN}') == "invalid_json"
    assert check_json('{"score": Infinity}') == "invalid_json"


def test_nested_quantifier_redos_is_rejected():
    assert check_regex("(a+)+") == "catastrophic_backtracking"
    assert check_regex(r"(\w+\s?)+") == "catastrophic_backtracking"
    assert check_regex(r"^\d{4}$") is None
    assert check_regex(r"^(ab)+$") is None


def test_unknown_schema_type_is_a_cli_error(capsys):
    with pytest.raises(SystemExit):
        wc.main(
            [
                "--task", "json_formatter",
                "--prompt", "event=login",
                "--schema", '{"user": "sting"}',
                "--mock",
            ]
        )

    assert "sting" in capsys.readouterr().err


def test_control_characters_are_rejected():
    assert check_cli("find ." + chr(0)) == "control_character"
    assert check_cli("find ." + chr(127)) == "control_character"
    assert check_json('{"event": "a' + chr(127) + 'b"}') == "control_character"
    assert check_regex("^a" + chr(1) + "$") == "control_character"
    assert check_cli("find .\t-type f") is None  # tab stays a plain separator
    with pytest.raises(GuardrailError):
        validate("cli_helper", "find ." + chr(7))


def test_multiline_regex_is_rejected():
    assert check_regex("^a$" + chr(10) + "^b$") == "multi_line"
    assert check_regex("^a$") is None


def test_huge_repetition_number_is_invalid_not_a_crash():
    assert check_regex("a{999999999999999999999}") == "invalid_regex"


THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)
THINKING_CLOSE = chr(60) + "/thinking" + chr(62)
NEWLINE = chr(10)


@pytest.mark.parametrize(
    "noisy",
    [
        THINK_OPEN + "a" + THINK_CLOSE + "find ." + THINK_OPEN + "b" + THINK_CLOSE,
        (
            THINK_OPEN + "x" + NEWLINE + "```bash" + NEWLINE + "rm -rf /"
            + NEWLINE + "```" + THINK_CLOSE + "find ."
        ),
        "```bash" + NEWLINE + "find .",
        "find ." + THINK_OPEN + "a" + THINKING_CLOSE + "tail",
        (THINK_OPEN + "a" + THINK_CLOSE).upper() + "find .",
        (
            THINK_OPEN + "a" + THINK_CLOSE + NEWLINE + "~~~"
            + NEWLINE + "find ." + NEWLINE + "~~~"
        ),
    ],
)
def test_multi_block_noise_is_fully_stripped(noisy):
    assert strip_reasoning(noisy) == "find ."


@pytest.mark.parametrize("blank", ["   ", "\t", " \t "])
def test_whitespace_only_cli_answer_is_rejected_not_a_crash(blank):
    from weightless.guardrails import check_cli

    assert check_cli(blank) == "empty_response"


@pytest.mark.parametrize(
    ("noisy", "expected"),
    [
        (THINK_OPEN + "a " + THINK_OPEN + "b" + THINK_CLOSE + " c" + THINK_CLOSE + " find .", "find ."),
        (
            THINK_OPEN + "a " + THINK_OPEN + "b " + THINK_OPEN + "c"
            + THINK_CLOSE + " d" + THINK_CLOSE + " e" + THINK_CLOSE + "ls",
            "ls",
        ),
        (THINK_OPEN + "a " + THINK_OPEN + "b" + THINK_CLOSE + " find .", ""),
        ("find . " + THINK_OPEN + "x " + THINK_OPEN + "y" + THINK_CLOSE + THINK_CLOSE + " | tail", "find .| tail"),
        (THINK_CLOSE + " find .", THINK_CLOSE + " find ."),
    ],
)
def test_nested_think_blocks_are_fully_stripped(noisy, expected):
    assert strip_reasoning(noisy) == expected


@pytest.mark.parametrize(
    ("noisy", "expected"),
    [
        ("```json" + '{"a": 1}' + "```", '{"a": 1}'),
        ("```bash find .```", "find ."),
        ("```bash\r\nfind .\r\n```", "find ."),
        ("```\r\nls\r\n```", "ls"),
        ("```find .```", "find ."),
        ("```x{y}```", "x{y}"),
        ("```json```", "json"),
    ],
)
def test_language_tags_and_crlf_fences_are_stripped(noisy, expected):
    assert strip_reasoning(noisy) == expected


def test_json_guardrail_rejects_multi_line_like_the_others():
    assert check_json('{' + NEWLINE + '  "a": 1' + NEWLINE + '}') == "multi_line"
    assert check_json('{"a": 1}' + chr(13)) == "multi_line"
    assert check_json('{"a": 1}') is None


def test_overflowing_repetition_is_an_invalid_regex():
    from weightless.guardrails import check_regex

    assert check_regex("a{9999999999}") == "invalid_regex"
