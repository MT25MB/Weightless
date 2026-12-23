"""Offline tests for the fifth deterministic verifier: shell_pipeline_v1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts import filter_data as fd
from weightless.guardrails import (
    PIPELINE_FIRST_TOKENS,
    check_shell_pipeline,
    split_pipeline,
    validate,
)
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "tasks" / "shell_pipeline.yaml"
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden" / "shell_pipeline.jsonl"
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)

VALID = "find . -type f -name '*.log' | sort | head -5"


@pytest.fixture
def config():
    return load_task_config(CONFIG_PATH)


@pytest.fixture
def validator(config):
    return fd.RowValidator(config, dedupe=False)


def make_row(config, response: str) -> dict:
    return {
        "prompt": "count log files",
        "response": response,
        "task_id": config.task_id,
        "teacher_model": "t",
    }


def test_the_config_is_a_pipeline_task(config):
    assert config.task_id == "shell_pipeline_v1"
    assert config.task_type == "shell_pipeline"
    assert "find" in config.validation.allowed_first_tokens


def test_input_redirection_is_rejected():
    assert check_shell_pipeline("sort < input.txt") == "redirection"


def test_a_quoted_comparison_is_not_a_redirection():
    assert check_shell_pipeline("awk '$1 < 10' access.log | sort") is None
    assert check_shell_pipeline("awk '{ print $1 > 10 }' access.log | sort") is None


def test_every_golden_row_is_accepted(config):
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
    validator = fd.RowValidator(config, dedupe=False)

    assert len(rows) == 6
    for row in rows:
        assert validator.validate(row) is None, row["response"]


def test_a_valid_pipeline_passes_both_verifiers(config, validator):
    assert check_shell_pipeline(VALID) is None
    assert validator.validate(make_row(config, VALID)) is None


@pytest.mark.parametrize(
    "raw",
    [
        THINK_OPEN + "plan" + THINK_CLOSE + "\n```bash\n" + VALID + "\n```",
        "```sh\n" + VALID + "\n```",
        "```" + VALID + "```",
        "`" + VALID + "`",
    ],
)
def test_fences_and_think_are_stripped_before_the_check(config, raw):
    validator = fd.RowValidator(config, dedupe=False)
    stripped = em.prepare_prediction(raw)

    assert stripped == VALID
    assert validator.validate(make_row(config, stripped)) is None


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (VALID + "\n" + VALID, "multi_line"),
        (VALID + chr(13) + "tail", "multi_line"),
        ("find . | xargs rm -rf /", "blocked_substring:rm -rf /"),
        ("sudo find . | head", "blocked_substring:sudo"),
        ("find . | chmod 777 x", "blocked_substring:chmod 777"),
        ("find . | bash", "disallowed_first_token"),
        ("find .", "not_a_pipeline"),
        ("find . || head", "shell_chaining:||"),
        ("find . | head > out.txt", "redirection"),
        ("find . | 'unclosed", "unbalanced_quotes"),
        ("find . | | head", "empty_stage"),
    ],
)
def test_rejections_agree_between_verifiers(config, validator, response, reason):
    verdict = validator.validate(make_row(config, response))

    assert verdict == reason
    assert check_shell_pipeline(response) == reason


def test_quoted_pipes_do_not_split_stages():
    assert split_pipeline("grep 'a|b' file | wc -l") == ["grep 'a|b' file", "wc -l"]


def test_the_runtime_and_config_allow_lists_agree(config):
    assert set(PIPELINE_FIRST_TOKENS) == {
        token.casefold() for token in config.validation.allowed_first_tokens
    }


def test_the_runtime_enforces_the_task_contract():
    validate("shell_pipeline", VALID)
    with pytest.raises(Exception) as excinfo:
        validate("shell_pipeline", "find . | sudo tee x")
    assert "blocked_substring" in str(excinfo.value)


def test_pending_ledger_rows_are_preserved():
    payload = json.loads((REPO_ROOT / "docs" / "data" / "benchmarks.json").read_text(encoding="utf-8"))

    for row in payload["tiers"]:
        if row["tier"] in {"tier1_constrained_cpu", "tier2_extreme_edge"}:
            assert row["measured"] is False
            assert row["p95_latency_ms"] is None
