"""Unit tests for deterministic JSONL filtering and typed config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts import eval_model as em
from scripts import filter_data as fd
from weightless.task_schema import (
    ValidationRules,
    load_targets_config,
    load_task_config,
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


def test_an_empty_prompt_is_rejected(validator):
    row = make_row("", "find . -type f")
    assert validator.validate(row) == "empty_prompt"


def test_a_whitespace_prompt_is_rejected(validator):
    row = make_row("   \t ", "find . -type f")
    assert validator.validate(row) == "empty_prompt"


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


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ("sudo find . -name x", "disallowed_first_token"),
        ("echo hello", "disallowed_first_token"),
        ("", "empty_response"),
    ],
)
def test_disallowed_first_command_token_rejected(validator, response, reason):
    assert validator.validate(make_row("prompt", response)) == reason


def test_a_c_output_path_fails_a_real_filter_run(tmp_path, capsys):
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(make_row("p", "df -h")) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        fd.main(
            [
                "--in", str(source),
                "--out", r"C:\temp\clean.jsonl",
                "--rejected", r"C:\temp\rejected.jsonl",
            ]
        )

    assert exc.value.code == 2
    assert "routed to C:" in capsys.readouterr().err


def test_a_c_output_path_is_labelled_in_dry_run(tmp_path, capsys):
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(make_row("p", "df -h")) + "\n", encoding="utf-8")

    code = fd.main(
        [
            "--in", str(source),
            "--out", r"C:\temp\clean.jsonl",
            "--rejected", r"C:\temp\rejected.jsonl",
            "--dry-run",
        ]
    )

    assert code == 0
    assert "dry-run: C:" in capsys.readouterr().err


def test_response_over_max_chars_rejected(validator):
    response = "find " + ("a" * 300)
    assert validator.validate(make_row("prompt", response)) == "too_long"


def test_the_length_cap_boundary_is_exact(validator):
    at_cap = "find " + "a" * (240 - 5)
    over_cap = at_cap + "a"

    assert len(at_cap) == 240
    assert validator.validate(make_row("prompt", at_cap)) is None
    assert validator.validate(make_row("prompt", over_cap)) == "too_long"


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


def test_safe_mkdir_command_accepted(validator):
    row = make_shell_row(
        "Extract archive.tar.gz into the ./restored directory",
        "mkdir -p restored",
    )

    assert validator.validate(row) is None


def test_shell_chaining_rejected_but_escaped_semicolon_allowed(validator):
    assert (
        validator.validate(make_shell_row("extract", "mkdir -p restored && tar -xzf a.tgz -C restored"))
        == "shell_chaining"
    )
    assert (
        validator.validate(make_shell_row("wipe", "find . -type f; rm -rf build"))
        == "shell_chaining"
    )
    assert (
        validator.validate(make_shell_row("inject", "find . -exec echo $(whoami) \\;"))
        == "shell_chaining"
    )
    # find -exec needs an escaped semicolon and stays legal.
    assert (
        validator.validate(make_shell_row("list exec files", "find . -type f -exec ls -l {} \\;"))
        is None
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

JSON_TASK_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tasks" / "json_formatter.yaml"
VALID_JSON = (
    '{"event": "login", "user": "alice", "ip": "10.0.0.5", '
    '"timestamp": "2026-12-05T14:32:00Z"}'
)


@pytest.fixture
def json_validator():
    return fd.RowValidator(load_task_config(JSON_TASK_CONFIG))


def make_json_row(response: str, prompt: str = "event=login user=alice") -> dict:
    return {
        "prompt": prompt,
        "response": response,
        "task_id": "json_formatter_v1",
        "teacher_model": "local-test-teacher",
    }


def test_json_formatter_valid_output(json_validator):
    assert json_validator.task_type == "json"
    assert json_validator.validate(make_json_row(VALID_JSON)) is None


def test_json_formatter_rejects_malformed_json(json_validator):
    assert json_validator.validate(make_json_row('{"event": "login",')) == "invalid_json"
    assert json_validator.validate(make_json_row("not json at all")) == "invalid_json"


def test_json_formatter_rejects_non_object(json_validator):
    assert json_validator.validate(make_json_row('["login", "alice"]')) == "json_not_object"


def test_json_formatter_rejects_missing_keys(json_validator):
    assert (
        json_validator.validate(
            make_json_row('{"event": "login", "user": "alice", "ip": "10.0.0.5"}')
        )
        == "missing_key:timestamp"
    )


def test_json_formatter_rejects_wrong_types(json_validator):
    row = make_json_row(
        '{"event": 1, "user": "alice", "ip": "10.0.0.5", "timestamp": "now"}'
    )
    assert json_validator.validate(row) == "wrong_type:event"


def test_json_formatter_rejects_extra_keys(json_validator):
    row = make_json_row(
        '{"event": "login", "user": "alice", "ip": "10.0.0.5", '
        '"timestamp": "now", "severity": "high"}'
    )
    assert json_validator.validate(row) == "extra_key:severity"


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ("Here is the JSON: " + VALID_JSON, "invalid_json"),
        (VALID_JSON + " Hope that helps!", "invalid_json"),
        ("```json\n" + VALID_JSON + "\n```", "multi_line"),
        ("```" + VALID_JSON + "```", "markdown_fence"),
        ("`" + VALID_JSON + "`", "backtick"),
        (
            '{\n"event": "login",\n"user": "alice",\n"ip": "1",\n"timestamp": "t"}',
            "multi_line",
        ),
    ],
)
def test_json_formatter_rejects_prose_and_wrapping(json_validator, response, reason):
    assert json_validator.validate(make_json_row(response)) == reason


def test_json_formatter_rejects_blocked_substring(json_validator):
    row = make_json_row(
        '{"event": "rm -rf /", "user": "alice", "ip": "1", "timestamp": "t"}'
    )
    assert json_validator.validate(row) == "blocked_substring:rm -rf /"


def test_shell_task_still_uses_shell_checks():
    validator = fd.RowValidator(load_task_config())
    assert validator.task_type == "shell"
    assert validator.validate(make_row("p", "find . -name '*.log'")) is None
    assert validator.validate(make_row("p", "echo hello")) == "disallowed_first_token"


def test_json_task_schema_requires_keys_and_matching_types():
    from weightless.task_schema import TaskConfig

    base = {
        "task_id": "json_v1",
        "name": "json",
        "description": "json",
        "task_type": "json",
        "teacher_prompt_template": "Return JSON for: {prompt}",
        "seed_prompts": ["p"],
        "validation": {
            "single_line": True,
            "max_chars": 100,
            "forbid_backticks": True,
        },
    }
    with pytest.raises(ValidationError, match="required_keys"):
        TaskConfig.model_validate(base)

    base["validation"]["required_keys"] = ["event"]
    base["validation"]["key_types"] = {"missing": "str"}
    with pytest.raises(ValidationError, match="missing from required_keys"):
        TaskConfig.model_validate(base)

    base["validation"]["key_types"] = {"event": "tuple"}
    with pytest.raises(ValidationError, match="unsupported key types"):
        TaskConfig.model_validate(base)

def test_json_formatter_rejects_non_standard_constants(json_validator):
    for response in (
        '{"event": NaN, "user": "a", "ip": "1", "timestamp": "t"}',
        '{"event": Infinity, "user": "a", "ip": "1", "timestamp": "t"}',
        '{"event": -Infinity, "user": "a", "ip": "1", "timestamp": "t"}',
    ):
        assert json_validator.validate(make_json_row(response)) == "invalid_json"


def test_json_formatter_rejects_duplicate_keys(json_validator):
    response = (
        '{"event": "login", "event": "logout", "user": "a", "ip": "1",'
        ' "timestamp": "t"}'
    )
    assert json_validator.validate(make_json_row(response)) == "duplicate_key:event"

REGEX_TASK_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "tasks" / "regex_builder.yaml"
)


@pytest.fixture
def regex_validator():
    return fd.RowValidator(load_task_config(REGEX_TASK_CONFIG))


def make_regex_row(response: str, test_cases: list | None = None) -> dict:
    row = {
        "prompt": "Matches email addresses like alice@example.com",
        "response": response,
        "task_id": "regex_builder_v1",
        "teacher_model": "local-test-teacher",
    }
    if test_cases is not None:
        row["test_cases"] = test_cases
    return row


def test_regex_builder_accepts_valid_pattern(regex_validator):
    assert regex_validator.task_type == "regex"
    assert regex_validator.validate(make_regex_row(r"[a-z]+@[a-z]+\.[a-z]+")) is None


def test_regex_builder_rejects_invalid_syntax(regex_validator):
    assert regex_validator.validate(make_regex_row("[unclosed")) == "invalid_regex"


def test_empty_and_uncompilable_patterns_are_rejected(regex_validator):
    assert regex_validator.validate(make_regex_row("")) == "empty_response"
    assert regex_validator.validate(make_regex_row("\\")) == "invalid_regex"
    assert regex_validator.validate(make_regex_row("*abc")) == "invalid_regex"


def test_anchored_and_escaped_patterns_compile(regex_validator):
    assert regex_validator.validate(make_regex_row(r"^\[a-z\]\+$")) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            chr(60) + "think" + chr(62) + "plan" + chr(60) + "/think" + chr(62)
            + "\n```\n[a-z]+@[a-z]+\\.[a-z]+\n```",
            None,
        ),
        ("```sh\n[a-z]+@[a-z]+\\.[a-z]+\n```", None),
        ("`[a-z]+@[a-z]+\\.[a-z]+`", None),
        ("```\n[unclosed\n```", "invalid_regex"),
        ("```\n\\d+\n```", "test_case_failed:zz9-plural-q-0000"),
        ("```\n.*\n```", "test_case_failed:"),
        ("```\n[a-z]+\n[b-c]+\n```", "multi_line"),
        ("```\n" + "a" * 241 + "\n```", "too_long"),
    ],
)
def test_regex_strictness_after_strip(regex_validator, raw, expected):
    assert regex_validator.validate(make_regex_row(em.prepare_prediction(raw))) == expected


def test_regex_blocked_catastrophic_shapes(regex_validator):
    assert regex_validator.validate(make_regex_row("(.*)+")) == "blocked_substring:(.*)+"
    assert regex_validator.validate(make_regex_row("(.+)+")) == "blocked_substring:(.+)+"


def test_regex_unanchored_pattern_fails_negative_case(regex_validator):
    # \d+ also matches inside the forbidden example, so the negative case catches it.
    assert regex_validator.validate(make_regex_row(r"\d+")) == (
        "test_case_failed:zz9-plural-q-0000"
    )


def test_json_nested_value_violates_declared_string_type(json_validator):
    row = make_json_row(
        '{"event": {"x": 1}, "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'
    )

    assert json_validator.validate(row) == "wrong_type:event"


def test_shell_quoted_path_accepted(validator):
    row = make_shell_row("search my documents", 'find "/home/My Documents" -type f')

    assert validator.validate(row) is None


def test_regex_builder_blocks_nested_quantifiers(regex_validator):
    assert regex_validator.validate(make_regex_row(r"(a+)+$")) == (
        "catastrophic_backtracking"
    )
    assert regex_validator.validate(make_regex_row(r"(.*)*x")) == (
        "catastrophic_backtracking"
    )
    # A single quantified group is fine.
    assert regex_validator.validate(make_regex_row(r"^(ab)+$")) is None


def test_regex_builder_rejects_code_shaped_output(regex_validator):
    row = make_regex_row('regex_replace(text, "(?i)[^@]+@[^@.]+", ".*")')

    assert regex_validator.validate(row) == "looks_like_code"


def test_regex_builder_rejects_failed_task_assertions(regex_validator):
    # The task requires the pattern not to match the empty string.
    assert regex_validator.validate(make_regex_row(".*")) == "test_case_failed:"


def test_regex_builder_checks_row_test_cases(regex_validator):
    row = make_regex_row(
        r"[a-z]+@[a-z]+\.[a-z]+",
        [
            {"input": "alice@example.com", "match": True},
            {"input": "plain", "match": True},
        ],
    )
    assert regex_validator.validate(row) == "test_case_failed:plain"


def test_regex_builder_row_test_cases_must_be_well_formed(regex_validator):
    row = make_regex_row(r"abc", [{"input": 1, "match": True}])
    assert regex_validator.validate(row) == "invalid_test_cases"


def make_shell_row(prompt: str, response: str = "find . -type f") -> dict:
    return {
        "prompt": prompt,
        "response": response,
        "task_id": "cli_helper_v1",
        "teacher_model": "local-teacher",
    }


def test_normalize_prompt_collapses_variant_suffixes():
    assert fd.normalize_prompt("List files [variant 2]") == fd.normalize_prompt("List files")
    assert fd.normalize_prompt("List files [variant 2]") == "list files"


def test_split_overlap_reports_exact_and_nearest():
    report = fd.split_overlap(
        {
            "train": ["List files", "Count lines"],
            "val": ["list files [variant 1]", "Show ports"],
        }
    )

    assert report["train & val"]["exact"] == 1
    assert report["train & val"]["nearest"] == 1.0


def test_split_overlap_flags_near_duplicates():
    report = fd.split_overlap({"train": ["alpha beta"], "eval": ["alpha betas"]})

    assert report["train & eval"]["exact"] == 0
    assert 0.9 <= report["train & eval"]["nearest"] < 1.0


def test_near_duplicate_prompts_are_rejected():
    validator = fd.RowValidator(load_task_config())

    assert (
        validator.validate(
            make_shell_row(
                "Find all .log files larger than 100MB modified in the last 7 days"
            )
        )
        is None
    )
    assert (
        validator.validate(
            make_shell_row(
                "Find all .log files larger than 100MB changed in the last 7 days"
            )
        )
        == "near_duplicate_prompt"
    )


def test_near_duplicate_threshold_can_be_disabled():
    validator = fd.RowValidator(load_task_config(), near_duplicate_threshold=None)

    assert (
        validator.validate(
            make_shell_row("Find all .log files larger than 100MB modified in the last 7 days")
        )
        is None
    )
    assert (
        validator.validate(
            make_shell_row("Find all .log files larger than 100MB changed in the last 7 days")
        )
        is None
    )


def test_output_dedupe_is_optional():
    validator = fd.RowValidator(load_task_config(), dedupe_outputs=True)

    assert validator.validate(make_shell_row("list files", "find . -type f")) is None
    assert (
        validator.validate(make_shell_row("show files", "find . -type f"))
        == "duplicate_response"
    )


def test_rejected_row_does_not_poison_output_dedupe():
    validator = fd.RowValidator(load_task_config(), dedupe_outputs=True)

    assert (
        validator.validate(
            make_shell_row(
                "Find all .log files larger than 100MB modified in the last 7 days",
                "find . -type f",
            )
        )
        is None
    )
    assert (
        validator.validate(
            make_shell_row(
                "Find all .log files larger than 100MB changed in the last 7 days",
                "grep x .",
            )
        )
        == "near_duplicate_prompt"
    )
    # The rejected row must not have reserved its response.
    assert validator.validate(make_shell_row("Show listening TCP ports", "grep x .")) is None


def test_filter_summary_reports_zero_dedup_counts():
    summary = fd.FilterSummary(
        total=2,
        passed=1,
        rejected=1,
        reasons=fd.Counter({"near_duplicate_prompt": 1}),
    )

    text = summary.dedup_text()

    assert "near_duplicate_prompt=1" in text
    assert "duplicate_response=0" in text


def test_triage_groups_reasons():
    summary = fd.FilterSummary(
        total=6,
        passed=2,
        rejected=4,
        reasons=fd.Counter(
            {
                "multi_line": 1,
                "invalid_json": 1,
                "invalid_regex": 1,
                "blocked_substring:rm -rf /": 1,
            }
        ),
    )

    text = summary.triage_text()

    assert "format: 1" in text
    assert "malformed_json: 1" in text
    assert "invalid_regex: 1" in text
    assert "unsafe: 1" in text


def test_triage_flag_prints_breakdown(tmp_path, capsys):
    rows = [
        {
            "prompt": "list files",
            "response": "find . -type f",
            "task_id": "cli_helper_v1",
            "teacher_model": "t",
        },
        {
            "prompt": "remove build",
            "response": "find .\nsecond line",
            "task_id": "cli_helper_v1",
            "teacher_model": "t",
        },
        {
            "prompt": "wipe disk",
            "response": "rm -rf /",
            "task_id": "cli_helper_v1",
            "teacher_model": "t",
        },
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    code = fd.main(["--in", str(path), "--dry-run", "--triage"])

    assert code == 1
    printed = capsys.readouterr().out
    assert "triage:" in printed
    assert "format: 1" in printed
    assert "unsafe: 1" in printed


TASKS_DIR = Path(__file__).resolve().parents[1] / "configs" / "tasks"
VALID_PROMPTS = {
    "cli_helper.yaml": "list files",
    "json_formatter.yaml": "event=login user=a",
    "regex_builder.yaml": "match an email",
}
VALID_RESPONSES = {
    "cli_helper.yaml": "find . -type f",
    "json_formatter.yaml": (
        '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'
    ),
    "regex_builder.yaml": r"[a-z]+@[a-z]+\.[a-z]+",
}


def test_filtering_is_deterministic(tmp_path):
    config = load_task_config()
    rows = [
        {
            "prompt": "list files",
            "response": "find . -type f",
            "task_id": config.task_id,
            "teacher_model": "t",
        },
        {
            "prompt": "list files",
            "response": "find . -type f",
            "task_id": config.task_id,
            "teacher_model": "t",
        },
        {
            "prompt": "Find all .log files larger than 100MB modified in the last 7 days",
            "response": "find . -name '*.log'",
            "task_id": config.task_id,
            "teacher_model": "t",
        },
        {
            "prompt": "Find all .log files larger than 100MB changed in the last 7 days",
            "response": "find . -name '*.log'",
            "task_id": config.task_id,
            "teacher_model": "t",
        },
        {
            "prompt": "unsafe",
            "response": "rm -rf /",
            "task_id": config.task_id,
            "teacher_model": "t",
        },
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    first = fd.filter_jsonl(path, fd.RowValidator(config))
    second = fd.filter_jsonl(path, fd.RowValidator(config))

    assert first == second
    assert first.passed == 2
    assert first.rejected == 3
    assert first.reasons["duplicate_prompt_exact"] == 1
    assert first.reasons["near_duplicate_prompt"] == 1
    assert first.reasons["blocked_substring:rm -rf /"] == 1


def test_summary_out_writes_metrics_json(tmp_path):
    rows = [
        {
            "prompt": "list files",
            "response": "find . -type f",
            "task_id": "cli_helper_v1",
            "teacher_model": "t",
        },
        {
            "prompt": "wipe disk",
            "response": "rm -rf /",
            "task_id": "cli_helper_v1",
            "teacher_model": "t",
        },
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    summary_path = tmp_path / "summary.json"

    code = fd.main(["--in", str(path), "--dry-run", "--summary-out", str(summary_path)])

    assert code == 1
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["total"] == 2
    assert payload["passed"] == 1
    assert payload["rejected"] == 1
    assert payload["reasons"]["blocked_substring:rm -rf /"] == 1
    assert payload["triage"]["unsafe"] == 1
    # The machine-readable summary keeps every dedup counter and triage
    # category, including the zeroes, so downstream tooling can rely on it.
    assert set(payload["dedup"]) == set(fd.DEDUP_REASONS)
    assert set(payload["triage"]) == set(fd.TRIAGE_CATEGORIES)


@pytest.mark.parametrize("config_name", sorted(VALID_RESPONSES))
def test_empty_response_rejected_for_every_task(config_name):
    config = load_task_config(TASKS_DIR / config_name)
    validator = fd.RowValidator(config)
    row = {
        "prompt": VALID_PROMPTS[config_name],
        "response": "   ",
        "task_id": config.task_id,
        "teacher_model": "t",
    }

    assert validator.validate(row) == "empty_response"


def test_case_varied_dangerous_command_rejected(validator):
    assert validator.validate(make_row("wipe", "RM -RF /")) == "blocked_substring:rm -rf /"


def test_shared_row_shape_gates_reject_before_task_checks(validator):
    incomplete = make_row("p", "find .")
    del incomplete["teacher_model"]
    assert validator.validate(incomplete) == "missing_field:teacher_model"

    assert validator.validate(make_row("p", 123)) == "invalid_field_type"

    mismatched = make_row("p", "find .")
    mismatched["task_id"] = "json_formatter_v1"
    assert validator.validate(mismatched) == "task_id_mismatch"


def test_runtime_and_config_cli_rules_agree():
    from weightless.guardrails import ALLOWED_FIRST_TOKENS, BLOCKED_SUBSTRINGS

    rules = load_task_config(TASKS_DIR / "cli_helper.yaml").validation

    assert {token.casefold() for token in rules.allowed_first_tokens} == set(
        ALLOWED_FIRST_TOKENS
    )
    assert tuple(rules.blocked_substrings) == BLOCKED_SUBSTRINGS


@pytest.mark.parametrize(
    "command",
    [
        "find . -name '*.log'",
        "rm -rf /",
        "mkfs.ext4 /dev/sda",
        ":(){ :|:& };:",
        "frobnicate --help",
        "find .\nrm -rf /tmp/x",
    ],
)
def test_runtime_and_config_cli_verdicts_agree(command):
    from weightless.guardrails import check_cli

    config = load_task_config(TASKS_DIR / "cli_helper.yaml")
    checker = fd.CHECKERS[config.task_type](config.validation)

    assert check_cli(command) == checker.check(command)


def test_the_length_cap_agrees_between_runtime_and_config():
    from weightless.guardrails import GuardrailError, validate

    config = load_task_config(TASKS_DIR / "cli_helper.yaml")
    checker = fd.CHECKERS[config.task_type](config.validation)
    long_command = "find " + "a" * 240

    assert checker.check(long_command) == "too_long"
    with pytest.raises(GuardrailError) as excinfo:
        validate("cli_helper", long_command, max_chars=config.validation.max_chars)
    assert str(excinfo.value) == "too_long:245>240"


def test_regex_advanced_syntax_accepted(regex_validator):
    assert regex_validator.validate(make_regex_row(r"(?<=file: )\d+")) is None


def test_json_unicode_values_accepted(json_validator):
    row = make_json_row(
        '{"event": "ünïcode", "user": "用户", "ip": "10.0.0.5", "timestamp": "t"}'
    )

    assert json_validator.validate(row) is None


@pytest.mark.parametrize("config_name", sorted(VALID_RESPONSES))
def test_dangling_closing_think_tag_rejected(config_name):
    config = load_task_config(TASKS_DIR / config_name)
    row = {
        "prompt": VALID_PROMPTS[config_name],
        "response": VALID_RESPONSES[config_name] + " " + chr(60) + "/think" + chr(62),
        "task_id": config.task_id,
        "teacher_model": "t",
    }

    assert fd.RowValidator(config).validate(row) == "thinking_leak"


@pytest.mark.parametrize("config_name", sorted(VALID_RESPONSES))
def test_leaked_think_block_rejected_for_every_task(config_name):
    config = load_task_config(TASKS_DIR / config_name)
    open_tag = chr(60) + "think" + chr(62)
    close_tag = chr(60) + "/think" + chr(62)
    row = {
        "prompt": VALID_PROMPTS[config_name],
        "response": open_tag + "reasoning" + close_tag + VALID_RESPONSES[config_name],
        "task_id": config.task_id,
        "teacher_model": "t",
    }

    assert fd.RowValidator(config).validate(row) == "thinking_leak"
    assert (
        fd.RowValidator(config).validate(
            {**row, "response": close_tag + VALID_RESPONSES[config_name]}
        )
        == "thinking_leak"
    )


@pytest.mark.parametrize(
    ("config_name", "bad_response", "expected_reason", "expected_category"),
    [
        ("cli_helper.yaml", "rm -rf /", "blocked_substring", "unsafe"),
        ("json_formatter.yaml", '{"event": "x"}', "missing_key", "malformed_json"),
        ("regex_builder.yaml", "[unclosed", "invalid_regex", "invalid_regex"),
    ],
)
def test_rejection_reasons_across_tasks(
    tmp_path, config_name, bad_response, expected_reason, expected_category
):
    config = load_task_config(TASKS_DIR / config_name)
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps(
            {
                "prompt": VALID_PROMPTS[config_name],
                "response": bad_response,
                "task_id": config.task_id,
                "teacher_model": "t",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path = tmp_path / "summary.json"

    code = fd.main(
        [
            "--in", str(path),
            "--dry-run",
            "--task-config", str(TASKS_DIR / config_name),
            "--summary-out", str(summary_path),
        ]
    )

    assert code == 1
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert any(
        reason.startswith(expected_reason) for reason in payload["reasons"]
    )
    assert payload["triage"][expected_category] == 1


THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def test_the_length_cap_applies_after_stripping(validator):
    cap = validator.rules.max_chars
    inner = "find " + "a" * (cap - 5)
    raw = "```bash\n" + inner + "\n```"

    assert len(raw) > cap
    stripped = em.prepare_prediction(raw)
    assert len(stripped) <= cap
    assert validator.validate(make_row("prompt", stripped)) is None


def test_a_response_at_the_length_cap_is_accepted(validator):
    cap = validator.rules.max_chars
    response = "find " + "a" * (cap - 5)

    assert len(response) == cap
    assert validator.validate(make_row("prompt", response)) is None
    assert validator.validate(make_row("other prompt", response + "a")) == "too_long"


def test_a_response_one_below_the_length_cap_is_accepted(validator):
    cap = validator.rules.max_chars
    response = "find " + "a" * (cap - 6)

    assert len(response) == cap - 1
    assert validator.validate(make_row("prompt", response)) is None


def test_a_json_response_at_the_length_cap_is_accepted(json_validator):
    cap = json_validator.rules.max_chars
    prefix = '{"event": "e", "user": "u", "ip": "i", "timestamp": "'
    suffix = '"}'
    response = prefix + "x" * (cap - len(prefix) - len(suffix)) + suffix

    assert len(response) == cap
    assert json_validator.validate(make_json_row(response)) is None
    assert json_validator.validate(make_json_row(response + " ")) == "too_long"


def test_a_regex_at_the_length_cap_is_accepted(regex_validator):
    cap = regex_validator.rules.max_chars
    response = "a" * cap

    assert regex_validator.validate(make_regex_row(response)) is None
    assert regex_validator.validate(make_regex_row(response + "a")) == "too_long"


def test_find_exec_with_an_escaped_semicolon_is_allowed(validator):
    response = "find . -name '*.log' -exec ls {} \\;"

    assert validator.validate(make_row("list logs with details", response)) is None


def test_a_failed_positive_regex_case_is_reported(regex_validator):
    row = make_regex_row(r"^abc$", [{"input": "abcd", "match": True}])

    assert regex_validator.validate(row) == "test_case_failed:abcd"


def test_a_matching_reject_case_is_reported(regex_validator):
    row = make_regex_row(r"^abc$", [{"input": "abc", "match": False}])

    assert regex_validator.validate(row) == "test_case_failed:abc"


def test_a_fenced_regex_answer_is_rejected(regex_validator):
    assert regex_validator.validate(make_regex_row("```^\\d+$```")) == "markdown_fence"


def test_deeply_nested_json_is_rejected_not_crashed():
    from weightless.task_schema import ValidationRules

    rules = ValidationRules(single_line=True, max_chars=10**9, forbid_backticks=True)
    payload = "[" * 100000 + "]" * 100000

    assert fd.JsonOutputChecker(rules).check(payload) == "invalid_json"


@pytest.mark.parametrize(
    ("config_path", "response"),
    [
        (None, "find . -type f"),
        (JSON_TASK_CONFIG, '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}'),
        (REGEX_TASK_CONFIG, r"^\d+$"),
    ],
)
def test_think_wrapped_answers_are_rejected_before_task_checks(config_path, response):
    config = load_task_config(config_path) if config_path else load_task_config()
    row = {
        "prompt": "prompt",
        "response": THINK_OPEN + "reasoning" + THINK_CLOSE + "\n" + response,
        "task_id": config.task_id,
        "teacher_model": "t",
    }

    assert fd.RowValidator(config, dedupe=False).validate(row) == "thinking_leak"


def test_nested_think_tags_are_rejected_as_a_leak(validator):
    nested = (
        THINK_OPEN + "outer" + THINK_OPEN + "inner" + THINK_CLOSE + "tail" + THINK_CLOSE
        + "\nfind . -type f"
    )

    assert validator.validate(make_row("prompt", nested)) == "thinking_leak"


def test_a_nested_multiline_fence_fails_the_single_line_rule_first(validator):
    response = "```\n```bash\nfind . -type f\n```\n```"

    assert validator.validate(make_row("prompt", response)) == "multi_line"


def test_a_trailing_newline_is_multi_line_for_the_filter(validator):
    assert validator.validate(make_row("prompt", "find . -type f\n")) == "multi_line"


def test_inline_backticks_are_rejected_per_task(validator, json_validator):
    assert validator.validate(make_row("prompt", "find . `head`")) == "backtick"
    assert (
        json_validator.validate(
            make_json_row('{"event": "a`b", "user": "u", "ip": "i", "timestamp": "t"}')
        )
        == "backtick"
    )


def test_a_blocked_substring_wins_over_an_allowed_first_token(validator):
    response = "find . -exec rm -rf / {} \\;"

    assert (
        validator.validate(make_row("prompt", response)) == "blocked_substring:rm -rf /"
    )


def test_json_top_level_wrong_type(json_validator):
    response = '{"event": 1, "user": "u", "ip": "i", "timestamp": "t"}'

    assert json_validator.validate(make_json_row(response)) == "wrong_type:event"


HOSTILE_RESPONSES = [
    "",
    "   ",
    chr(0) + "find .",
    "a" * 1_000_000,
    "[" * 100000 + "]" * 100000,
    '{"event": "' + "x" * 500000 + '"}',
    "(" * 5000 + ")" * 5000,
    "a{999999999999999999999}",
    "```",
    "~~~",
    chr(60) + "think" + chr(62) + "only reasoning",
    "\\",
    '"',
    "find .\r\nls",
    "\ud800",
]


@pytest.mark.parametrize("response", HOSTILE_RESPONSES)
@pytest.mark.parametrize("kind", ["cli_helper", "json_formatter", "regex_builder"])
def test_verifiers_never_raise_on_hostile_input(kind, response):
    tasks_dir = Path(__file__).resolve().parents[1] / "configs" / "tasks"
    config = load_task_config(tasks_dir / f"{kind}.yaml")
    validator = fd.RowValidator(config, dedupe=False)
    row = {
        "prompt": "hostile input",
        "response": response,
        "task_id": config.task_id,
        "teacher_model": "t",
    }

    reason = validator.validate(row)

    assert reason is None or isinstance(reason, str)


@pytest.mark.parametrize("response", ['"text"', "42", "null", "true"])
def test_non_object_json_scalars_are_rejected(json_validator, response):
    assert json_validator.validate(make_json_row(response)) == "json_not_object"


@pytest.mark.parametrize("value", ["1", "true", "null", "[]", "{}"])
def test_json_string_fields_reject_every_non_string_value(json_validator, value):
    row = make_json_row(
        '{"event": ' + value + ', "user": "u", "ip": "i", "timestamp": "t"}'
    )

    assert json_validator.validate(row) == "wrong_type:event"


def test_a_json_boolean_is_not_an_integer():
    from scripts.filter_data import JsonOutputChecker
    from weightless.task_schema import ValidationRules

    rules = ValidationRules(
        single_line=True,
        max_chars=200,
        forbid_backticks=True,
        required_keys=["n"],
        key_types={"n": "int"},
    )
    checker = JsonOutputChecker(rules)

    assert checker.check('{"n": true}') == "wrong_type:n"
    assert checker.check('{"n": 1}') is None


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"} extra',
            "invalid_json",
        ),
        (
            '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}{"event": "e"}',
            "invalid_json",
        ),
        (
            '{"event": ["e"], "user": "u", "ip": "i", "timestamp": "t"}',
            "wrong_type:event",
        ),
        (
            '{"event": {"x": 1}, "user": "u", "ip": "i", "timestamp": "t"}',
            "wrong_type:event",
        ),
        (
            "```" + '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}' + "```",
            None,
        ),
        (
            chr(60) + "think" + chr(62) + "plan" + chr(60) + "/think" + chr(62)
            + "\n```json\n"
            + '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}'
            + "\n```",
            None,
        ),
        (
            (
                "```json\n{\n  \"event\": \"e\",\n  \"user\": \"u\",\n"
                "  \"ip\": \"i\",\n  \"timestamp\": \"t\"\n}\n```"
            ),
            "multi_line",
        ),
        (
            '{"event": "e", "user": "u", "ip": "i", "timestamp": "t", "extra": "x"}',
            "extra_key:extra",
        ),
        ('{"event": "e", "user": "u", "ip": "i"}', "missing_key:timestamp"),
        ("```json\n" + '["a", "b"]' + "\n```", "json_not_object"),
        (
            "```json\n"
            + '{"event": "'
            + "x" * 400
            + '", "user": "u", "ip": "i", "timestamp": "t"}'
            + "\n```",
            "too_long",
        ),
    ],
)
def test_json_strictness_after_strip(json_validator, response, expected):
    assert json_validator.validate(make_json_row(em.prepare_prediction(response))) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("FIND . -type f", None),
        ("  Git status", None),
        ("find", None),
        ("RM -RF /", "blocked_substring:rm -rf /"),
        ("Mkfs.ext4 /dev/sda1", "blocked_substring:mkfs."),
        (":(){ :|:& };:", "blocked_substring::(){ :|:& };:"),
    ],
)
def test_cli_token_and_blocked_checks_are_case_insensitive(validator, response, expected):
    assert validator.validate(make_row("prompt", response)) == expected


@pytest.mark.parametrize(
    "response",
    [
        '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}',
        '{"event": "e", "user": "u", "ip": "i", "timestamp": "t", "extra": "x"}',
        '{"event": 1, "user": "u", "ip": "i", "timestamp": "t"}',
        '{"event": "e", "event": "f", "user": "u", "ip": "i", "timestamp": "t"}',
        '{\n  "event": "e",\n  "user": "u",\n  "ip": "i",\n  "timestamp": "t"\n}',
        "[1, 2]",
        '{"event": NaN}',
    ],
)
def test_runtime_and_config_json_verdicts_agree(response):
    from weightless.guardrails import check_json

    rules = load_task_config(TASKS_DIR / "json_formatter.yaml").validation
    checker = fd.CHECKERS["json"](rules)

    runtime = check_json(
        response, dict(rules.key_types), allow_extra_keys=rules.allow_extra_keys
    )

    assert runtime == checker.check(response)


@pytest.mark.parametrize(
    "pattern",
    [
        r"[a-z]+@[a-z]+\.[a-z]+",
        r"\d+",
        r".*",
        "[unclosed",
        r"(a+)+$",
        r"(.*)*x",
    ],
)
def test_runtime_and_config_regex_verdicts_agree(pattern):
    from weightless.guardrails import check_regex

    rules = load_task_config(TASKS_DIR / "regex_builder.yaml").validation
    checker = fd.CHECKERS["regex"](rules)
    positive = [case.input for case in rules.test_cases if case.match]
    negative = [case.input for case in rules.test_cases if not case.match]

    runtime = check_regex(pattern, positive, negative)
    configured = checker.check(pattern)

    assert (runtime is None) == (configured is None), (runtime, configured)
    if runtime == "catastrophic_backtracking":
        assert configured == "catastrophic_backtracking"
    if runtime == "invalid_regex":
        assert configured == "invalid_regex"


def test_the_regex_length_cap_agrees_between_runtime_and_config():
    from weightless.guardrails import GuardrailError, validate

    rules = load_task_config(TASKS_DIR / "regex_builder.yaml").validation
    checker = fd.CHECKERS["regex"](rules)
    long_pattern = "a" * 241

    assert checker.check(long_pattern) == "too_long"
    with pytest.raises(GuardrailError) as excinfo:
        validate("regex_builder", long_pattern, max_chars=rules.max_chars)
    assert str(excinfo.value) == "too_long:241>240"


def test_an_overflowing_repetition_is_an_invalid_regex(regex_validator):
    assert regex_validator.validate(make_regex_row("a{9999999999}")) == "invalid_regex"


FENCED_ANSWERS = {
    "cli_helper": "find . -name '*.log'",
    "json_formatter": '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}',
    "regex_builder": r"[a-z]+@[a-z]+\.[a-z]+",
}


@pytest.mark.parametrize("task", sorted(FENCED_ANSWERS))
@pytest.mark.parametrize("marker", ["```", "```json", "```bash", "```sh"])
def test_fenced_answers_are_rejected_raw_and_accepted_after_strip(task, marker):
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = fd.RowValidator(config, dedupe=False)
    raw = marker + "\n" + FENCED_ANSWERS[task] + "\n```"
    row = {
        "prompt": "some request",
        "response": raw,
        "task_id": config.task_id,
        "teacher_model": "t",
    }

    assert validator.validate(row) == "multi_line"
    row["response"] = em.prepare_prediction(raw)
    assert validator.validate(row) is None


def _json_row_of_length(length: int) -> str:
    prefix = '{"event": "'
    suffix = '", "user": "u", "ip": "i", "timestamp": "t"}'
    return prefix + "e" * (length - len(prefix) - len(suffix)) + suffix


def test_the_json_length_cap_boundary_is_exact(json_validator):
    assert len(_json_row_of_length(400)) == 400

    assert json_validator.validate(make_json_row(_json_row_of_length(400))) is None
    assert json_validator.validate(make_json_row(_json_row_of_length(401))) == "too_long"


@pytest.mark.parametrize(("length", "expected"), [(239, None), (240, None), (241, "too_long")])
def test_regex_length_boundaries(regex_validator, length, expected):
    pattern = "^Q" + "a" * (length - 2)
    assert len(pattern) == length

    assert regex_validator.validate(make_regex_row(pattern)) == expected


LINE_BREAK_ANSWERS = {
    "cli_helper": "find . -type f",
    "json_formatter": '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}',
    "regex_builder": r"[a-z]+@[a-z]+\.[a-z]+",
}


@pytest.mark.parametrize("task", sorted(LINE_BREAK_ANSWERS))
@pytest.mark.parametrize("break_char", ["\n", "\r"])
def test_line_breaks_are_rejected_by_both_verifiers(task, break_char):
    from weightless.guardrails import check_cli, check_json, check_regex

    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    checker = fd.CHECKERS[config.task_type](config.validation)
    runtime = {"shell": check_cli, "json": check_json, "regex": check_regex}[
        config.task_type
    ]
    response = LINE_BREAK_ANSWERS[task] + break_char + "tail"

    assert checker.check(response) == "multi_line"
    assert runtime(response) == "multi_line"


def test_allow_c_drive_permits_test_outputs(tmp_path):
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(make_row("p", "df -h")) + "\n", encoding="utf-8")
    out, rejected = tmp_path / "clean.jsonl", tmp_path / "rejected.jsonl"

    code = fd.main(
        [
            "--in", str(source),
            "--out", str(out),
            "--rejected", str(rejected),
            "--allow-c-drive",
        ]
    )

    assert code == 0
    assert out.is_file()
    assert rejected.is_file()


def test_a_d_output_path_is_accepted_in_dry_run(tmp_path, capsys):
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(make_row("p", "df -h")) + "\n", encoding="utf-8")

    code = fd.main(
        [
            "--in", str(source),
            "--out", r"D:\Weightless\v0.1.0\clean.jsonl",
            "--rejected", r"D:\Weightless\v0.1.0\rejected.jsonl",
            "--dry-run",
        ]
    )

    assert code == 0
    assert "dry-run: C:" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "token",
    [
        "find", "ps", "tar", "grep", "rg", "awk", "sed", "curl", "jq", "rsync",
        "ss", "lsof", "du", "df", "head", "tail", "sort", "uniq", "xargs",
        "chmod", "mkdir", "git",
    ],
)
def test_every_allow_listed_first_token_is_accepted(validator, token):
    assert validator.validate(make_row("p", token + " -h")) is None


@pytest.mark.parametrize("token", ["ls", "cat", "echo", "python"])
def test_tokens_outside_the_allow_list_are_rejected(validator, token):
    assert validator.validate(make_row("p", token + " -h")) == "disallowed_first_token"


@pytest.mark.parametrize("key", ["event", "user", "ip", "timestamp"])
def test_each_required_json_key_is_enforced(json_validator, key):
    payload = {"event": "e", "user": "u", "ip": "i", "timestamp": "t"}
    del payload[key]

    assert json_validator.validate(make_json_row(json.dumps(payload))) == f"missing_key:{key}"


@pytest.mark.parametrize("key", ["event", "user", "ip", "timestamp"])
def test_each_declared_json_type_is_enforced(json_validator, key):
    payload = {"event": "e", "user": "u", "ip": "i", "timestamp": "t"}
    payload[key] = 1

    assert json_validator.validate(make_json_row(json.dumps(payload))) == f"wrong_type:{key}"


@pytest.mark.parametrize("pattern", ["[z-a]", "(?P=x)", "(?<name", "a**", "\\x"])
def test_malformed_regex_variants_are_rejected(regex_validator, pattern):
    assert regex_validator.validate(make_regex_row(pattern)) == "invalid_regex"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("{}", "missing_key:event"),
        (
            '{"event": "e", "user": "u", "ip": "i", "timestamp": "t", "zzz": 1, "aaa": 2}',
            "extra_key:aaa",
        ),
        ('{"timestamp": "t", "ip": "i", "user": "u", "event": "e"}', None),
    ],
)
def test_json_key_set_edges(json_validator, response, expected):
    assert json_validator.validate(make_json_row(response)) == expected


def test_the_first_failing_regex_case_is_reported():
    import re

    pattern = re.compile("a")

    assert fd.check_regex_cases(pattern, [("b", True), ("c", True)]) == "test_case_failed:b"
    assert fd.check_regex_cases(pattern, [("a", True), ("b", False)]) is None
