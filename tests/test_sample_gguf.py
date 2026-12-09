"""Offline tests for the targeted GGUF/Ollama sampler."""

from __future__ import annotations

import pytest

from scripts import sample_gguf as sg

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


@pytest.mark.parametrize("task", ("cli_helper", "json_formatter", "regex_builder"))
def test_mock_samples_pass_for_each_task(task, capsys):
    assert (
        sg.main(["--task", task, "--mock", "--prompt", "representative prompt"]) == 0
    )

    printed = capsys.readouterr().out
    assert "verdict:    pass" in printed
    assert "summary: 1/1 passed" in printed


def test_rejection_reason_is_displayed(capsys):
    assert (
        sg.main(
            [
                "--task", "cli_helper", "--mock",
                "--mock-response", "rm -rf /",
                "--prompt", "wipe the disk",
            ]
        )
        == 0
    )

    printed = capsys.readouterr().out
    assert "verdict:    blocked_substring:rm -rf /" in printed
    assert "summary: 0/1 passed" in printed


def test_think_blocks_are_stripped_before_the_gate(capsys):
    answer = THINK_OPEN + "plan" + THINK_CLOSE + "find . -type f"

    sg.main(
        ["--task", "cli_helper", "--mock", "--mock-response", answer, "--prompt", "p"]
    )

    printed = capsys.readouterr().out
    assert "normalized: 'find . -type f'" in printed
    assert "verdict:    pass" in printed


def test_batch_of_prompts(capsys):
    sg.main(["--task", "cli_helper", "--mock", "--prompt", "one", "--prompt", "two"])

    assert "summary: 2/2 passed" in capsys.readouterr().out


def test_dry_run_makes_no_call(capsys):
    assert (
        sg.main(
            ["--task", "cli_helper", "--quant", "Q8_0", "--dry-run", "--prompt", "p"]
        )
        == 0
    )

    printed = capsys.readouterr().out
    assert "[dry-run] no model call" in printed
    assert "weightless-v6-q8" in printed
    assert "verdict" not in printed


def test_missing_artifact_for_server_mode_reports_error(tmp_path, capsys):
    assert (
        sg.main(
            [
                "--task", "cli_helper", "--server-url", "http://127.0.0.1:8080",
                "--model-dir", str(tmp_path),
                "--prompt", "p",
            ]
        )
        == 1
    )

    assert "error:" in capsys.readouterr().err
