"""Offline tests for the multi-task distillation runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_multitask_distill as rmd
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return rmd.build_parser().parse_args(list(extra))


def test_work_and_ollama_dirs_must_route_to_d():
    from scripts.run_live_quant_build import drive_problems

    assert drive_problems(Path(r"D:\Weightless\v0.1.0")) == []
    assert drive_problems(Path(r"C:\Users\milan")) != []


def test_mock_generation_is_deterministic_and_seeded_with_bad_rows():
    first = rmd.mock_generate(["cli_helper", "json_formatter"], 8)
    second = rmd.mock_generate(["cli_helper", "json_formatter"], 8)

    assert first == second
    for task, rows in first.items():
        assert len(rows) == 8
        assert rows[3]["response"] == rmd.BAD_ANSWERS[task]
        assert rows[0]["response"] != rmd.BAD_ANSWERS[task]
        assert all(row["teacher_model"] == "mock-teacher" for row in rows)


def test_filter_keeps_valid_rows_and_rejects_bad_ones():
    configs = rmd.task_configs(list(rmd.TASKS))
    rows = [row for task in rmd.TASKS for row in rmd.mock_generate([task], 4)[task]]

    result = rmd.filter_rows(rows, configs)

    assert result["checked"] == len(rows)
    assert result["rejected"] == len(rmd.TASKS)  # exactly the fourth row of each task
    assert result["kept"] == len(rows) - len(rmd.TASKS)
    for task in rmd.TASKS:
        assert result["per_task"][task]["rejected"] == 1
    assert result["reasons"]


def test_filter_strips_think_blocks_before_gating():
    configs = rmd.task_configs(["cli_helper"])
    row = {
        "task_id": "cli_helper_v1",
        "teacher_model": "t",
        "prompt": "p",
        "response": chr(60) + "think" + chr(62) + "plan" + chr(60) + "/think" + chr(62) + "mkdir -p build",
    }

    result = rmd.filter_rows([row], configs)

    assert result["kept"] == 1
    assert result["rows"][0]["response"] == "mkdir -p build"


def test_split_is_80_10_10_with_no_overlap():
    rows = [
        {"task_id": "cli_helper_v1", "prompt": f"prompt {index}", "response": "find ."}
        for index in range(20)
    ]

    result = rmd.split_rows(rows)

    assert result["sizes"] == {"train": 16, "val": 2, "test": 2}
    assert result["ok"] is True
    assert all(value == 0 for value in result["overlap"].values())


def test_split_dedupes_before_cutting():
    rows = [
        {"task_id": "cli_helper_v1", "prompt": "same", "response": "a"},
        {"task_id": "cli_helper_v1", "prompt": "Same", "response": "b"},
        {"task_id": "cli_helper_v1", "prompt": "other", "response": "c"},
    ]

    result = rmd.split_rows(rows)

    assert result["deduplicated"] == 2


def test_split_is_deterministic_for_a_seed():
    rows = [{"task_id": "cli_helper_v1", "prompt": f"p{i}", "response": "x"} for i in range(10)]

    first = rmd.split_rows(rows)
    second = rmd.split_rows(rows)

    assert [row["prompt"] for row in first["splits"]["train"]] == [
        row["prompt"] for row in second["splits"]["train"]
    ]


def test_the_split_reports_per_task_balance():
    rows = [
        {"task_id": task, "prompt": f"{task} {index}", "response": "x"}
        for task in ("cli_helper_v1", "json_formatter_v1")
        for index in range(10)
    ]

    result = rmd.split_rows(rows)

    for task in ("cli_helper_v1", "json_formatter_v1"):
        counts = result["per_task"][task]
        assert set(counts) == {"train", "val", "test"}
        assert sum(counts.values()) == 10
    assert sum(result["sizes"].values()) == 20


def test_holdout_gaps_flags_a_task_missing_from_a_holdout_split():
    per_task = {
        "cli_helper_v1": {"train": 8, "val": 1, "test": 1},
        "json_formatter_v1": {"train": 3, "val": 1, "test": 0},
        "regex_builder_v1": {"train": 2, "val": 0, "test": 1},
    }

    assert rmd.holdout_gaps(per_task) == ["json_formatter_v1", "regex_builder_v1"]


def test_splits_are_written_as_jsonl(tmp_path):
    rows = [{"task_id": "cli_helper_v1", "prompt": f"p{i}", "response": "x"} for i in range(10)]
    result = rmd.split_rows(rows)

    paths = rmd.write_splits(result["splits"], tmp_path)

    assert set(paths) == {"train", "val", "test"}
    written = [
        json.loads(line)
        for line in paths["train"].read_text(encoding="utf-8").splitlines()
    ]
    assert len(written) == result["sizes"]["train"]


def test_mock_training_is_labelled_with_a_plan(tmp_path):
    result = rmd.train_stage(tmp_path, tmp_path / "work", "qwen2.5-0.5b-instruct", mock=True)

    assert result["ok"] is True
    assert result["label"] == "unmeasured: LoRA training not run in mock mode"
    assert "--train-data" in result["plan"]["command"]
    assert any("qwen2.5-0.5b-instruct" in part for part in result["plan"]["command"])


def test_real_training_records_the_exit_code(tmp_path):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    result = rmd.train_stage(tmp_path, tmp_path / "work", None, mock=False, runner=runner)

    assert result["ok"] is True
    assert result["exit"] == 0
    assert calls[0][1].endswith("train_student.py")


def test_a_full_mock_build_completes(tmp_path):
    report = rmd.run_build(args_for("--mock", "--count", "8", "--work-dir", str(tmp_path)))

    assert report["ok"] is True
    summary = report["summary"]
    assert summary["generated"] == 8 * len(rmd.TASKS)
    assert summary["rejected"] == len(rmd.TASKS) * (8 // 4)  # every fourth row is invalid
    split = report["stages"]["split"]
    assert summary["train"] + summary["val"] + summary["test"] == split["deduplicated"]
    assert split["deduplicated"] <= summary["kept"]  # variant prompts collapse
    assert report["stages"]["teacher"]["label"].startswith("unmeasured:")
    assert (tmp_path / "build" / "multitask" / "splits" / "train.jsonl").is_file()


def test_task_filtering_limits_the_build(tmp_path):
    report = rmd.run_build(args_for("--mock", "--count", "4", "--tasks", "regex_builder", "--work-dir", str(tmp_path)))

    assert report["tasks"] == ["regex_builder"]
    assert report["summary"]["generated"] == 4
    assert set(report["stages"]["filter"]["per_task"]) == {"regex_builder"}


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rmd.main(["--dry-run", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "split:" in out
    assert "train:" in out


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []


def test_unknown_task_and_bad_count_are_rejected():
    with pytest.raises(SystemExit):
        rmd.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        rmd.main(["--mock", "--count", "0"])
