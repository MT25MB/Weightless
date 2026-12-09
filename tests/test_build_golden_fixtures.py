"""Offline tests for the golden fixture builder."""

from __future__ import annotations

import json

import pytest

from scripts import build_golden_fixtures as bgf

TASKS = ("cli_helper", "json_formatter", "regex_builder")


def test_fixtures_are_valid_and_deterministic():
    for task in TASKS:
        rows = bgf.build_fixtures(task, seed=42)

        assert len(rows) == len(bgf.FIXTURES[task])
        assert rows == bgf.build_fixtures(task, seed=42)
        assert all(row["task_id"] for row in rows)


def test_invalid_fixture_is_rejected(monkeypatch):
    bad = ({"prompt": "wipe", "response": "rm -rf /"},)
    monkeypatch.setattr(bgf, "FIXTURES", {**bgf.FIXTURES, "cli_helper": bad})

    with pytest.raises(ValueError, match="fixture rejected"):
        bgf.build_fixtures("cli_helper")


def test_isolation_rejects_overlap():
    rows = {"cli_helper": [{"prompt": "Create a nested build directory"}]}

    with pytest.raises(ValueError, match="overlap"):
        bgf.check_isolation(rows, {"train": ["Create a nested build directory"]})


def test_isolation_reports_pairs():
    report = bgf.check_isolation(
        {"cli_helper": [{"prompt": "unique fixture prompt"}]},
        {"val": ["something else"]},
    )

    assert report["golden_fixtures & val"]["exact"] == 0


def test_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "fixtures"

    assert bgf.main(["--output-dir", str(out), "--dry-run"]) == 0

    assert not out.exists()
    assert "no files written" in capsys.readouterr().out


def test_main_writes_fixtures_and_summary(tmp_path):
    out = tmp_path / "fixtures"

    assert bgf.main(["--output-dir", str(out)]) == 0

    for task in TASKS:
        assert (out / f"{task}.jsonl").is_file()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["cli_helper"]["rows"] == len(bgf.FIXTURES["cli_helper"])
