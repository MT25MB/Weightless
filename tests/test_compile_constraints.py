"""Offline tests for the constraint compiler."""

from __future__ import annotations

import json

import pytest

from scripts import compile_constraints as cc


def test_compiled_artifacts_cover_each_task():
    artifacts = cc.compile_all(list(cc.TASKS))

    cli = artifacts["cli_helper"]
    assert "mkdir" in cli["allowed_first_tokens"]
    assert cli["task_type"] == "shell"

    formatter = artifacts["json_formatter"]
    assert formatter["json"]["required_keys"] == ["event", "user", "ip", "timestamp"]
    assert formatter["json"]["allow_extra_keys"] is False

    regex = artifacts["regex_builder"]
    assert regex["regex"]["test_cases"]

    assert all(item["runtime"]["num_ctx"] == 2048 for item in artifacts.values())
    assert all(item["runtime"]["think_strip"] is True for item in artifacts.values())
    assert all(item["sample_check"]["mismatches"] == [] for item in artifacts.values())


def test_compilation_is_deterministic():
    assert cc.compile_all(["cli_helper"]) == cc.compile_all(["cli_helper"])


def test_sample_mismatch_is_rejected(monkeypatch):
    bad = {"valid": ["rm -rf /"], "invalid": []}
    monkeypatch.setitem(cc.SAMPLES, "cli_helper", bad)

    with pytest.raises(ValueError, match="sample verdicts disagree"):
        cc.compile_all(["cli_helper"])


def test_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "constraints"

    assert cc.main(["--output-dir", str(out), "--dry-run"]) == 0

    assert not out.exists()
    assert "no files written" in capsys.readouterr().out


def test_main_writes_artifacts(tmp_path):
    out = tmp_path / "constraints"

    assert cc.main(["--output-dir", str(out)]) == 0

    for task in cc.TASKS:
        artifact = json.loads(
            (out / f"{task}.constraints.json").read_text(encoding="utf-8")
        )
        assert artifact["schema_version"] == cc.SCHEMA_VERSION
        assert artifact["sample_check"]["checked"] > 0
    assert (out / "summary.json").is_file()


def test_unknown_task_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        cc.main(["--tasks", "nope", "--output-dir", str(tmp_path)])
