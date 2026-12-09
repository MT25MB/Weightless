"""Offline tests for the GGUF integrity and parity runner."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import export_and_check_gguf as eg


def make_home(tmp_path: Path) -> Path:
    for quant in ("q8_0", "q4_k_m"):
        directory = tmp_path / "artifacts" / "student-multi-v6" / quant
        directory.mkdir(parents=True)
        (directory / f"student-multi-v6.{quant}.gguf").write_bytes(b"GGUF")
    return tmp_path


def test_resolve_and_check_artifacts(tmp_path):
    home = make_home(tmp_path)

    resolved = eg.resolve_artifacts(home, ["Q8_0", "Q4_K_M"], ["cli_helper"])

    assert resolved["cli_helper:Q8_0"] is not None
    assert eg.check_artifacts(resolved) == []


def test_missing_artifact_is_a_problem(tmp_path):
    resolved = eg.resolve_artifacts(tmp_path, ["Q8_0"], ["cli_helper"])

    assert eg.check_artifacts(resolved) == ["cli_helper:Q8_0: missing"]


def test_empty_artifact_is_a_problem(tmp_path):
    home = make_home(tmp_path)
    next((home / "artifacts" / "student-multi-v6" / "q8_0").glob("*.q8_0.gguf")).write_bytes(b"")

    problems = eg.check_artifacts(eg.resolve_artifacts(home, ["Q8_0"], ["cli_helper"]))

    assert problems == ["cli_helper:Q8_0: empty"]


def test_parity_agrees_on_identical_answers():
    rows = {"cli_helper": eg.load_rows("cli_helper")}
    factory = eg.mock_factory(rows)

    report = eg.parity(rows, ["Q8_0", "Q4_K_M"], factory)

    assert report["cli_helper"]["prompts"] > 0
    assert report["cli_helper"]["differ"] == 0
    assert report["cli_helper"]["agree"] == report["cli_helper"]["prompts"]


def test_parity_reports_disagreement():
    rows = {"cli_helper": eg.load_rows("cli_helper")[:1]}
    good = rows["cli_helper"][0]["response"]

    def factory(quant, task):
        return lambda prompt: good if quant == "Q8_0" else "rm -rf /"

    report = eg.parity(rows, ["Q8_0", "Q4_K_M"], factory)

    assert report["cli_helper"]["differ"] == 1
    difference = report["cli_helper"]["differences"][0]
    assert difference["verdicts"]["Q8_0"] == "pass"
    assert difference["verdicts"]["Q4_K_M"].startswith("blocked_substring")


def test_mock_run_writes_nothing_by_default(tmp_path, capsys):
    code = eg.main(["--mock", "--tasks", "cli_helper"])

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mock"] is True
    assert report["ok"] is True
    assert report["parity"]["cli_helper"]["differ"] == 0
    assert list(tmp_path.glob("*")) == []


def test_out_writes_the_report(tmp_path, capsys):
    out = tmp_path / "parity.json"

    assert eg.main(["--mock", "--tasks", "regex_builder", "--out", str(out)]) == 0

    assert json.loads(out.read_text(encoding="utf-8"))["mock"] is True
    capsys.readouterr()


def test_dry_run_prints_the_plan(tmp_path, capsys):
    assert (
        eg.main(["--dry-run", "--model-dir", str(tmp_path), "--tasks", "cli_helper"])
        == 0
    )

    printed = capsys.readouterr().out
    assert "[dry-run]" in printed
    assert "artifact: cli_helper:Q8_0 -> missing" in printed


def test_live_mode_fails_on_missing_artifacts(tmp_path, capsys):
    assert eg.main(["--tasks", "cli_helper", "--model-dir", str(tmp_path)]) == 1

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert "cli_helper:Q8_0: missing" in report["problems"]
