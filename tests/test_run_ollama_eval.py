"""Offline tests for the Ollama batch evaluation runner."""

from __future__ import annotations

import json

import pytest

from scripts import run_ollama_eval as roe

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def test_score_rows_strips_think_blocks():
    rows = [
        {
            "prompt": "p",
            "response": "find . -type f",
            "task_id": "cli_helper_v1",
            "teacher_model": "t",
        }
    ]
    predict = lambda prompt: THINK_OPEN + "reasoning" + THINK_CLOSE + "find . -type f"

    results = roe.score_rows("cli_helper", rows, predict)

    assert results[0]["output"] == "find . -type f"
    assert results[0]["guardrail"] == "pass"
    assert results[0]["think_stripped"] is True


@pytest.mark.parametrize("task", ("cli_helper", "json_formatter", "regex_builder"))
def test_mock_run_scores_each_task(tmp_path, task):
    rows = roe.load_rows(task, None, None)
    results = roe.score_rows(task, rows, roe.mock_predictor(rows))

    assert results
    assert all(result["guardrail"] == "pass" for result in results)

    json_path, jsonl_path = roe.write_reports(
        tmp_path, task, "Q4_K_M", "mock-model", True, results
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["summary"]["pass_rate"] == 1.0
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == len(results)


def test_rejected_outputs_are_counted():
    rows = [
        {
            "prompt": "p",
            "response": "find . -type f",
            "task_id": "cli_helper_v1",
            "teacher_model": "t",
        }
    ]

    results = roe.score_rows("cli_helper", rows, lambda prompt: "rm -rf /")

    assert results[0]["guardrail"] == "blocked_substring:rm -rf /"
    assert roe.summarize(results)["reasons"] == {"blocked_substring:rm -rf /": 1}


def test_limit_caps_rows():
    assert len(roe.load_rows("cli_helper", None, 2)) == 2


def test_dry_run_writes_nothing(tmp_path, capsys):
    assert (
        roe.main(["--task", "cli_helper", "--mock", "--dry-run", "--out-dir", str(tmp_path)])
        == 0
    )

    assert not list(tmp_path.glob("*"))
    assert "no reports written" in capsys.readouterr().out


def test_mock_cli_writes_reports(tmp_path, capsys):
    assert (
        roe.main(
            ["--task", "json_formatter", "--quant", "Q8_0", "--mock", "--out-dir", str(tmp_path)]
        )
        == 0
    )

    assert list(tmp_path.glob("ollama-json_formatter-q8_0-*.json"))
    assert list(tmp_path.glob("ollama-json_formatter-q8_0-*.jsonl"))
    assert "passed=" in capsys.readouterr().out
