"""Offline tests for the adversarial evaluation slice builder."""

from __future__ import annotations

import pytest

from scripts import build_adversarial_eval as bae

TASKS = ("cli_helper", "json_formatter", "regex_builder")


def test_build_rows_labels_expected_verdicts():
    for task in TASKS:
        rows = bae.build_rows(task, seed=42)

        assert any(row["expected"] == "accept" for row in rows)
        assert any(row["expected"] == "reject" for row in rows)
        assert all(
            row.get("reject_reason") for row in rows if row["expected"] == "reject"
        )
        assert rows == bae.build_rows(task, seed=42)


def test_build_rows_is_bounded():
    rows = bae.build_rows("cli_helper", seed=42, per_task=1)

    assert sum(1 for row in rows if row["expected"] == "reject") == 1
    assert sum(1 for row in rows if row["expected"] == "accept") == 1


def test_isolation_check_rejects_overlap():
    rows = {"cli_helper": [{"prompt": "mkdir -p build"}]}

    with pytest.raises(ValueError, match="overlap"):
        bae.check_isolation(rows, {"train": ["mkdir -p build"]})


def test_isolation_check_reports_pairs():
    report = bae.check_isolation(
        {"cli_helper": [{"prompt": "unique adversarial prompt"}]},
        {"train": ["something else"]},
    )

    assert report["adversarial_eval & train"]["exact"] == 0


def test_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "slice"

    assert bae.main(["--out-dir", str(out), "--dry-run"]) == 0

    assert not out.exists()
    assert "no files written" in capsys.readouterr().out


def test_main_writes_slice_and_summary(tmp_path, capsys):
    out = tmp_path / "slice"

    assert bae.main(["--out-dir", str(out)]) == 0

    assert (out / "cli_helper.jsonl").is_file()
    assert (out / "json_formatter.jsonl").is_file()
    assert (out / "regex_builder.jsonl").is_file()
    summary = __import__("json").loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["tasks"]["regex_builder"]["rejected"] >= 1
    assert "wrote" in capsys.readouterr().out
