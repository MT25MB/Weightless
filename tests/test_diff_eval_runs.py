"""Offline tests for comparing evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import diff_eval_runs as der


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return path


def row(prompt: str, guardrail: str = "pass", think_stripped: bool = False) -> dict:
    return {
        "prompt": prompt,
        "output": "find . -type f",
        "guardrail": guardrail,
        "think_stripped": think_stripped,
    }


def test_load_run_normalizes_prompts(tmp_path):
    path = write_jsonl(
        tmp_path / "run.jsonl",
        [row("List files", think_stripped=True), row("count lines", "multi_line")],
    )

    run = der.load_run(path)

    assert run["list files"]["guardrail"] is True
    assert run["list files"]["think_stripped"] is True
    assert run["count lines"]["guardrail"] is False


def test_regressions_and_fixes_are_classified(tmp_path):
    baseline = write_jsonl(
        tmp_path / "baseline.jsonl",
        [row("stable"), row("breaks now"), row("fixes now", "multi_line")],
    )
    candidate = write_jsonl(
        tmp_path / "candidate.jsonl",
        [row("stable"), row("breaks now", "invalid_json"), row("fixes now")],
    )

    report = der.diff_runs(der.load_run(baseline), der.load_run(candidate))

    assert report["newly_broken"] == ["breaks now"]
    assert report["newly_fixed"] == ["fixes now"]
    assert report["unchanged_pass"] == 1
    assert report["regressions"] is True


def test_think_stripping_changes_are_reported(tmp_path):
    baseline = write_jsonl(tmp_path / "a.jsonl", [row("p", think_stripped=False)])
    candidate = write_jsonl(tmp_path / "b.jsonl", [row("p", think_stripped=True)])

    report = der.diff_runs(der.load_run(baseline), der.load_run(candidate))

    assert report["think_stripping_changed"] == ["p"]


def test_prompts_unique_to_one_run_are_listed(tmp_path):
    baseline = write_jsonl(tmp_path / "a.jsonl", [row("old prompt")])
    candidate = write_jsonl(tmp_path / "b.jsonl", [row("new prompt")])

    report = der.diff_runs(der.load_run(baseline), der.load_run(candidate))

    assert report["only_in_baseline"] == ["old prompt"]
    assert report["only_in_candidate"] == ["new prompt"]
    assert report["regressions"] is False


def test_fail_on_regression_exit_codes(tmp_path, capsys):
    baseline = write_jsonl(tmp_path / "a.jsonl", [row("p")])
    candidate = write_jsonl(tmp_path / "b.jsonl", [row("p", "blocked_substring:rm -rf /")])
    common = ["--baseline-run", str(baseline), "--candidate-run", str(candidate)]

    assert der.main(common) == 0
    assert der.main([*common, "--fail-on-regression"]) == 1
    assert "regressed" in capsys.readouterr().err


def test_json_eval_report_is_supported(tmp_path):
    report = {
        "per_example": [
            {
                "prompt": "list files",
                "student": "find . -type f",
                "student_verifier_pass": True,
            },
            {
                "prompt": "bad",
                "student": "rm -rf /",
                "student_verifier_pass": False,
            },
        ]
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    run = der.load_run(path)

    assert run["list files"]["guardrail"] is True
    assert run["bad"]["guardrail"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    baseline = write_jsonl(tmp_path / "a.jsonl", [row("p")])
    candidate = write_jsonl(tmp_path / "b.jsonl", [row("p")])

    assert (
        der.main(
            ["--baseline-run", str(baseline), "--candidate-run", str(candidate), "--dry-run"]
        )
        == 0
    )

    assert "[dry-run]" in capsys.readouterr().out
