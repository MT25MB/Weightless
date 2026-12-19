"""Offline tests for the fourth deterministic verifier: sql_query_v1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts import filter_data as fd
from weightless.guardrails import check_sql, validate
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "tasks" / "sql_query.yaml"
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden" / "sql_query.jsonl"
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)

VALID = "select id, email from users where active = true"


@pytest.fixture
def config():
    return load_task_config(CONFIG_PATH)


@pytest.fixture
def validator(config):
    return fd.RowValidator(config, dedupe=False)


def make_row(config, response: str) -> dict:
    return {
        "prompt": "list active users",
        "response": response,
        "task_id": config.task_id,
        "teacher_model": "t",
    }


def test_the_config_is_a_sql_task(config):
    assert config.task_id == "sql_query_v1"
    assert config.task_type == "sql"
    assert config.validation.allowed_first_tokens == ["select", "with"]


def test_every_golden_row_is_accepted(config):
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
    validator = fd.RowValidator(config, dedupe=False)

    assert len(rows) == 6
    for row in rows:
        assert validator.validate(row) is None


def test_a_valid_query_passes_both_verifiers(config, validator):
    assert check_sql(VALID) is None
    assert validator.validate(make_row(config, VALID)) is None


@pytest.mark.parametrize(
    "raw",
    [
        THINK_OPEN + "plan" + THINK_CLOSE + "\n```sql\n" + VALID + "\n```",
        "```bash\n" + VALID + "\n```",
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
        ("delete from users where id = 1", "blocked_substring:delete from"),
        ("select 1 from t; drop table t", "blocked_substring:drop table"),
        ("select 1 from t; select 2 from t", "multiple_statements"),
        ("select (a from t", "unbalanced_parens"),
        ("select 'a from t", "unbalanced_quotes"),
        ("explain select 1 from t", "disallowed_first_token"),
        ("with x as (values (1))", "missing_select"),
        ("select 1", "missing_from"),
        ("select 1" + "\n" + "from t", "multi_line"),
    ],
)
def test_rejections_agree_between_verifiers(config, validator, response, reason):
    verdict = validator.validate(make_row(config, response))

    assert verdict == reason
    assert check_sql(response) == reason


def test_the_length_cap_applies_after_stripping(config, validator):
    padded = "select a from t where b = " + "'" + "x" * 400 + "'"
    fenced = "```sql\n" + padded + "\n```"

    assert len(padded) > 400
    assert validator.validate(make_row(config, em.prepare_prediction(fenced))) == "too_long"


def test_the_runtime_enforces_the_task_contract():
    validate("sql_query", VALID)
    with pytest.raises(Exception) as excinfo:
        validate("sql_query", "update users set admin = true")
    assert "blocked_substring" in str(excinfo.value)
