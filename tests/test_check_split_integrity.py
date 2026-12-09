"""Offline tests for the split integrity auditor."""

from __future__ import annotations

import json

import pytest

from scripts import check_split_integrity as csi

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def row(task_id: str, prompt: str, response: str) -> dict:
    return {"task_id": task_id, "prompt": prompt, "response": response}


def write_split(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8")
    return path


def pair(report: dict, left: str, right: str) -> dict:
    return report["overlap"][f"{left} & {right}"]


def test_exact_duplicate_across_splits_is_leakage():
    splits = {
        "train": [row("cli_helper_v1", "list logs", "find .")],
        "eval": [row("cli_helper_v1", "list logs", "find .")],
    }

    report = csi.analyze_splits(splits, ["cli_helper"])

    assert pair(report, "eval", "train")["prompt_exact"] == 1
    assert report["leakage"] is True
    assert report["leaking_pairs"] == ["eval & train"]


def test_normalized_duplicate_is_leakage_even_without_exact_match():
    splits = {
        "train": [row("cli_helper_v1", "list logs", "find .")],
        "val": [row("cli_helper_v1", "List  Logs", "find . -type f")],
    }

    report = csi.analyze_splits(splits, ["cli_helper"])

    overlap = pair(report, "train", "val")
    assert overlap["prompt_exact"] == 0
    assert overlap["prompt_normalized"] == 1
    assert overlap["leaking"] is True


def test_think_blocks_are_stripped_before_keying():
    splits = {
        "train": [row("cli_helper_v1", "p1", "mkdir -p build")],
        "val": [row("cli_helper_v1", "p2", THINK_OPEN + "plan" + THINK_CLOSE + "mkdir -p build")],
    }

    report = csi.analyze_splits(splits, ["cli_helper"])

    assert pair(report, "train", "val")["target_normalized"] == 1


def test_think_residue_is_counted_per_split():
    splits = {
        "eval": [row("cli_helper_v1", "p", "find . " + THINK_CLOSE)],
        "train": [row("cli_helper_v1", "q", "find .")],
    }

    report = csi.analyze_splits(splits, ["cli_helper"])

    assert report["splits"]["eval"]["think_residue"] == 1
    assert report["summary"]["think_residue"] == 1


def test_gate_violations_are_counted_per_task():
    splits = {
        "eval": [
            row("regex_builder_v1", "years", "(a+)+"),
            row("cli_helper_v1", "dirs", "mkdir -p build"),
        ]
    }

    report = csi.analyze_splits(splits, ["cli_helper", "regex_builder"])

    assert report["splits"]["eval"]["gate_violations"] == {"catastrophic_backtracking": 1}
    assert report["splits"]["eval"]["by_task"] == {"cli_helper": 1, "regex_builder": 1}


def test_rows_of_unrequested_tasks_are_skipped():
    splits = {"train": [row("cli_helper_v1", "a", "find ."), row("regex_builder_v1", "b", r"^\d{4}$")]}

    report = csi.analyze_splits(splits, ["cli_helper"])

    assert report["splits"]["train"]["rows"] == 1
    assert report["splits"]["train"]["skipped_other_tasks"] == 1


def test_mock_fixtures_contain_known_leaks():
    report = csi.analyze_splits(csi.MOCK_SPLITS, list(csi.TASKS))

    assert report["leakage"] is True
    assert {"train & val", "eval & train"} <= {name for name, values in report["overlap"].items() if values["leaking"]}


def test_read_split_of_a_missing_pattern_is_empty(tmp_path):
    assert csi.read_split(tmp_path / "data" / "nope.jsonl") == []


def test_malformed_jsonl_reports_the_line(tmp_path, capsys):
    path = write_split(tmp_path / "data" / "broken.jsonl", [row("cli_helper_v1", "a", "find .")])
    path.write_text(path.read_text(encoding="utf-8") + "not json\n", encoding="utf-8")

    code = csi.main(["--root", str(tmp_path), "--split", "broken=data/broken.jsonl"])

    assert code == 1
    assert ":2: invalid JSON" in capsys.readouterr().err


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = csi.main(["--root", str(tmp_path), "--dry-run"])

    assert code == 0
    assert not (tmp_path / "reports").exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "split train" in out
    assert "absent" in out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert csi.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / csi.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert set(payload["splits"]) == set(csi.MOCK_SPLITS)
    assert payload["summary"]["leaking_pairs"] >= 2


def test_fail_on_leakage_sets_the_exit_code(tmp_path):
    assert csi.main(["--mock", "--output-dir", str(tmp_path)]) == 0
    assert csi.main(["--mock", "--output-dir", str(tmp_path), "--fail-on-leakage"]) == 1


def test_split_override_is_used(tmp_path):
    write_split(tmp_path / "data" / "custom.jsonl", [row("cli_helper_v1", "a", "find .")])
    output = tmp_path / "out"

    assert csi.main(
        ["--root", str(tmp_path), "--split", "custom=data/custom.jsonl", "--output-dir", str(output)]
    ) == 0

    payload = json.loads((output / csi.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["splits"]["custom"]["rows"] == 1


def test_split_override_validation():
    assert csi.parse_split_overrides(["train=data/train.jsonl"]) == {"train": "data/train.jsonl"}
    with pytest.raises(ValueError):
        csi.parse_split_overrides(["train"])
    with pytest.raises(ValueError):
        csi.parse_split_overrides(["=data/train.jsonl"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        csi.main(["--mock", "--tasks", "nope"])
