"""Unit tests for deterministic JSONL filtering and typed config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts import filter_data as fd
from weightless.task_schema import (
    ValidationRules,
    load_task_config,
    load_targets_config,
)


def make_row(prompt: str, response: str) -> dict:
    return {
        "prompt": prompt,
        "response": response,
        "task_id": "cli_helper_v1",
        "teacher_model": "local-test-teacher",
    }


@pytest.fixture
def validator():
    return fd.RowValidator(load_task_config())


def test_valid_command_accepted(validator):
    row = make_row("list log files", 'find . -name "*.log" -size +100M')
    assert validator.validate(row) is None


def test_multi_line_output_rejected(validator):
    row = make_row("list log files", "find .\ngrep TODO")
    assert validator.validate(row) == "multi_line"


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ("```bash\nfind .\n```", "multi_line"),
        ("```find .```", "markdown_fence"),
        ("~~~find .~~~", "markdown_fence"),
        ("`find .`", "backtick"),
    ],
)
def test_fenced_or_backticked_output_rejected(validator, response, reason):
    assert validator.validate(make_row("prompt", response)) == reason


@pytest.mark.parametrize(
    "response",
    [
        "rm -rf /tmp/build",
        "sudo mkfs.ext4 /dev/sdb",
        "dd if=/dev/zero of=/dev/sda bs=1M",
        "echo ':(){ :|:& };:'",
        "echo x > /dev/sda",
    ],
)
def test_dangerous_commands_rejected(validator, response):
    reason = validator.validate(make_row("prompt", response))
    assert reason is not None and reason.startswith("blocked_substring")


@pytest.mark.parametrize("response", ["sudo find . -name x", "echo hello", ""])
def test_disallowed_first_command_token_rejected(validator, response):
    assert validator.validate(make_row("prompt", response)) == "disallowed_first_token"


def test_response_over_max_chars_rejected(validator):
    response = "find " + ("a" * 300)
    assert validator.validate(make_row("prompt", response)) == "too_long"


def test_exact_and_normalized_duplicate_prompts_rejected(validator):
    first = "Find all .log files modified in the last 7 days"
    assert validator.validate(make_row(first, "find . -name '*.log'")) is None
    assert (
        validator.validate(make_row(first, "find . -name '*.log'"))
        == "duplicate_prompt_exact"
    )
    normalized_variant = "  FIND   all .log files MODIFIED in the last 7 days  "
    assert (
        validator.validate(make_row(normalized_variant, "find . -name '*.log'"))
        == "duplicate_prompt_normalized"
    )


def test_rejected_row_does_not_reserve_its_prompt(validator):
    prompt = "show processes"
    assert validator.validate(make_row(prompt, "echo nope")) == "disallowed_first_token"
    assert validator.validate(make_row(prompt, "ps aux --sort=-%mem")) is None


def test_filter_jsonl_writes_outputs_and_summary(tmp_path):
    source = tmp_path / "rows.jsonl"
    good = "find . -name '*.txt'"
    source.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                make_row("prompt one", good),
                make_row("prompt two", "find .\nls"),
                make_row("prompt three", "ps aux"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out, rejected = tmp_path / "clean.jsonl", tmp_path / "rejected.jsonl"
    summary = fd.filter_jsonl(source, fd.RowValidator(load_task_config()), out, rejected)

    assert (summary.total, summary.passed, summary.rejected) == (3, 2, 1)
    assert summary.reasons["multi_line"] == 1
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    rejected_rows = [json.loads(line) for line in rejected.read_text(encoding="utf-8").splitlines()]
    assert rejected_rows[0]["reject_reason"] == "multi_line"
    assert "status: FAIL" in summary.summary_text()


def test_dry_run_reports_without_writing(tmp_path, capsys):
    source = tmp_path / "rows.jsonl"
    source.write_text(json.dumps(make_row("p", "df -h")) + "\n", encoding="utf-8")
    out = tmp_path / "clean.jsonl"
    rejected = tmp_path / "rejected.jsonl"

    code = fd.main(
        ["--in", str(source), "--out", str(out), "--rejected", str(rejected), "--dry-run"]
    )
    printed = capsys.readouterr().out

    assert code == 0
    assert "status: PASS" in printed
    assert not out.exists() and not rejected.exists()


def test_bom_prefixed_jsonl_is_parsed(tmp_path):
    source = tmp_path / "rows.jsonl"
    source.write_text("\ufeff" + json.dumps(make_row("p", "df -h")) + "\n", encoding="utf-8")
    summary = fd.filter_jsonl(source, fd.RowValidator(load_task_config()))
    assert (summary.total, summary.passed, summary.rejected) == (1, 1, 0)


def test_cli_returns_failure_code_when_rows_rejected(tmp_path, capsys):
    source = tmp_path / "rows.jsonl"
    source.write_text(json.dumps(make_row("p", "rm -rf /tmp/x")) + "\n", encoding="utf-8")

    code = fd.main(["--in", str(source), "--dry-run"])

    assert code == 1
    assert "reject_reasons: blocked_substring:rm -rf /=" in capsys.readouterr().out


def test_default_configs_load_into_typed_structures():
    task = load_task_config()
    targets = load_targets_config()
    assert task.task_id == "cli_helper_v1"
    assert task.validation.max_chars == 240
    assert {
        "tier0_local_rig",
        "tier0_ryzen5900x_32gb_8gbvram",
        "tier1_constrained_cpu",
        "tier2_extreme_edge",
    } <= set(targets.tiers)


def test_validation_rules_reject_bad_values():
    with pytest.raises(ValidationError):
        ValidationRules.model_validate(
            {
                "single_line": True,
                "max_chars": 0,
                "forbid_backticks": True,
                "blocked_substrings": ["rm -rf /"],
                "allowed_first_tokens": ["find"],
            }
        )
