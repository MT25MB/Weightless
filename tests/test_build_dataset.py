"""Offline tests for filtering task datasets and writing train/val splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import build_dataset as bd
from scripts import eval_model as em
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIGS = [
    REPO_ROOT / "configs" / "tasks" / name
    for name in ("cli_helper.yaml", "json_formatter.yaml", "regex_builder.yaml")
]
BAD_RESPONSES = {
    "cli_helper.yaml": "rm -rf /tmp\nsecond line",
    "json_formatter.yaml": "not json",
    "regex_builder.yaml": "[unclosed",
}


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    for config_path in TASK_CONFIGS:
        config = load_task_config(config_path)
        rows = em.mock_suite_rows(config, count=5)
        bad = dict(rows[0])
        bad["prompt"] = bad["prompt"] + " [bad]"
        bad["response"] = BAD_RESPONSES[config_path.name]
        rows.append(bad)
        (raw / f"{config_path.stem}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\nnot-json\n",
            encoding="utf-8",
        )
    return raw


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_build_dataset_filters_and_splits(raw_dir, tmp_path):
    out = tmp_path / "dataset"

    payload = bd.build_dataset(
        TASK_CONFIGS, raw_dir, out, seed=42, val_ratio=0.2
    )

    assert payload["totals"] == {"total": 21, "kept": 15, "rejected": 6}
    assert payload["splits"]["train"] + payload["splits"]["val"] == 15
    assert payload["splits"]["val"] >= 1
    for task in payload["tasks"]:
        assert task["kept"] == 5
        assert task["rejected"] == 2
        assert "invalid_json" in task["reasons"]
        assert (out / "clean" / f"{task['task_id']}.jsonl").is_file()
        assert (out / "rejected" / f"{task['task_id']}.jsonl").is_file()

    assert len(read_jsonl(out / "train.jsonl")) + len(
        read_jsonl(out / "val.jsonl")
    ) == 15
    summary = json.loads((out / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["splits"] == payload["splits"]


def test_validate_splits_reports_cross_split_duplicates():
    config = load_task_config()
    row = {
        "task_id": config.task_id,
        "teacher_model": "test-teacher",
        "prompt": "shared prompt",
        "response": "find . -type f",
    }

    payload = bd.validate_splits([dict(row)], [dict(row)], [config])

    assert payload["train"] == {"rows": 1, "kept": 1, "rejected": 0, "reasons": {}}
    assert payload["val"]["rejected"] == 1
    assert payload["val"]["reasons"] == {"duplicate_prompt_exact": 1}


def test_splits_are_deterministic(raw_dir, tmp_path):
    first = bd.build_dataset(TASK_CONFIGS, raw_dir, tmp_path / "a", seed=7, val_ratio=0.2)
    second = bd.build_dataset(TASK_CONFIGS, raw_dir, tmp_path / "b", seed=7, val_ratio=0.2)

    assert first["splits"] == second["splits"]
    assert (tmp_path / "a" / "train.jsonl").read_text(encoding="utf-8") == (
        tmp_path / "b" / "train.jsonl"
    ).read_text(encoding="utf-8")


def test_split_dataset_edge_cases():
    rows = [{"i": index} for index in range(10)]

    train, val = bd.split_dataset(rows, seed=42, val_ratio=0.1)
    assert (len(train), len(val)) == (9, 1)
    assert bd.split_dataset(rows, seed=42, val_ratio=0.1) == (train, val)
    assert bd.split_dataset(rows[:1], seed=42) == (rows[:1], [])
    assert bd.split_dataset(rows, seed=42, val_ratio=0)[1] == []
    with pytest.raises(ValueError, match="val_ratio"):
        bd.split_dataset(rows, val_ratio=1)


def test_dry_run_writes_nothing(raw_dir, tmp_path):
    out = tmp_path / "dataset"

    payload = bd.build_dataset(TASK_CONFIGS, raw_dir, out, dry_run=True)

    assert payload["totals"]["kept"] == 15
    assert not out.exists()


def test_missing_raw_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="raw data not found"):
        bd.build_dataset(TASK_CONFIGS, tmp_path / "missing", tmp_path / "out")


def test_main_writes_summary(raw_dir, tmp_path, capsys):
    out = tmp_path / "dataset"

    code = bd.main(
        ["--raw-dir", str(raw_dir), "--out-dir", str(out), "--val-ratio", "0.2"]
    )

    assert code == 0
    printed = capsys.readouterr().out
    assert "cli_helper_v1: kept=5 rejected=2" in printed
    assert "splits:" in printed
    assert (out / "dataset_summary.json").is_file()


def test_dedup_metrics_are_reported(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [
        {
            "prompt": "Find all .log files larger than 100MB modified in the last 7 days",
            "response": "find . -type f -name '*.log'",
            "task_id": "cli_helper_v1",
            "teacher_model": "local-teacher",
        },
        {
            "prompt": "Find all .log files larger than 100MB changed in the last 7 days",
            "response": "find . -type f -name '*.log'",
            "task_id": "cli_helper_v1",
            "teacher_model": "local-teacher",
        },
    ]
    (raw / "cli_helper.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    out = tmp_path / "dataset"

    code = bd.main(
        [
            "--task-config", str(REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml"),
            "--raw-dir", str(raw),
            "--out-dir", str(out),
        ]
    )

    assert code == 0
    payload = json.loads((out / "dataset_summary.json").read_text(encoding="utf-8"))
    task = payload["tasks"][0]
    assert task["kept"] == 1
    assert task["dedup"]["near_duplicate_prompt"] == 1
    assert "dedup: near_duplicate_prompt=1" in capsys.readouterr().out


def test_a_deeply_nested_line_is_rejected_not_a_crash(tmp_path):
    path = tmp_path / "raw.jsonl"
    path.write_text("[" * 100000 + "]" * 100000 + "\n", encoding="utf-8")

    rows, invalid = bd.read_jsonl(path)

    assert rows == []
    assert invalid[0]["reject_reason"] == "invalid_json"
