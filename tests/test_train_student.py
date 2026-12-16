"""Offline tests for training-plan construction and backend injection."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import ClassVar

import pytest

from scripts import train_student as ts
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "configs" / "tasks"


def write_split(path: Path, prompts: list[str]) -> None:
    rows = [
        {
            "prompt": prompt,
            "response": "find . -maxdepth 1 -type f",
            "task_id": "cli_helper_v1",
            "teacher_model": "local-teacher",
        }
        for prompt in prompts
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def test_generalization_summary_flags_a_large_gap():
    assert ts.generalization_summary(1.0, 1.5) == {
        "generalization_gap": 0.5,
        "overfitting_warning": False,
    }
    flagged = ts.generalization_summary(1.0, 3.0)
    assert flagged["generalization_gap"] == 2.0
    assert flagged["overfitting_warning"] is True
    assert ts.generalization_summary(None, 2.0) == {
        "generalization_gap": None,
        "overfitting_warning": False,
    }


def test_collect_metrics_reports_generalization_gap():
    history = [{"loss": 1.0, "epoch": 1}, {"eval_loss": 2.5, "epoch": 1}]

    metrics = ts.collect_metrics(history, {"eval_loss": 2.5})

    assert metrics["generalization_gap"] == 1.5
    assert metrics["overfitting_warning"] is True


def test_dry_run_validates_splits_and_writes_nothing(tmp_path, capsys):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["prompt one", "prompt two"])
    write_split(val_path, ["prompt three"])
    output_dir = tmp_path / "student"

    code = ts.main(
        [
            "--train-data", str(train_path),
            "--val-data", str(val_path),
            "--output-dir", str(output_dir),
            "--base-model", "local-base",
            "--epochs", "3",
            "--seed", "7",
            "--dry-run",
        ]
    )
    printed = capsys.readouterr().out

    assert code == 0
    assert "[dry-run] no model files written" in printed
    plan = json.loads(printed[printed.index("{"):])
    assert plan["train_rows"] == 2
    assert plan["val_rows"] == 1
    assert plan["epochs"] == 3
    assert plan["seed"] == 7
    assert not output_dir.exists()


def test_non_object_split_rows_are_reported(tmp_path):
    from weightless.task_schema import load_task_config

    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    train.write_text('42\n[1, 2]\n', encoding="utf-8")
    val.write_text(
        '{"prompt": "p", "response": "find .", "task_id": "cli_helper_v1", "teacher_model": "t"}\n',
        encoding="utf-8",
    )

    train_rows, val_rows, problems = ts.load_splits(
        train, val, ts.RowValidator(load_task_config())
    )

    assert train_rows == []
    assert val_rows
    assert problems == ["train:1: invalid_row", "train:2: invalid_row"]


def test_duplicate_prompt_across_splits_is_reported(tmp_path):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["shared prompt"])
    write_split(val_path, ["SHARED  PROMPT"])
    validator = ts.RowValidator(load_task_config())

    train_rows, val_rows, problems = ts.load_splits(train_path, val_path, validator)

    assert len(train_rows) == 1
    assert val_rows == []
    assert any("duplicate_prompt_normalized" in problem for problem in problems)


def test_multi_task_splits_validate_per_task(tmp_path):
    configs = [
        load_task_config(TASKS_DIR / name)
        for name in ("cli_helper.yaml", "json_formatter.yaml")
    ]
    cli_row = {
        "task_id": "cli_helper_v1",
        "teacher_model": "t",
        "prompt": "list files",
        "response": "find . -type f",
    }
    json_row = {
        "task_id": "json_formatter_v1",
        "teacher_model": "t",
        "prompt": "parse this note",
        "response": '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
    }
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    for path, rows in ((train_path, [cli_row, json_row]), (val_path, [dict(cli_row, prompt="another cli")])):
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )

    train_rows, val_rows, problems = ts.load_splits(
        train_path, val_path, {config.task_id: ts.RowValidator(config) for config in configs}
    )

    assert problems == []
    assert [row["task_id"] for row in train_rows] == ["cli_helper_v1", "json_formatter_v1"]
    assert len(val_rows) == 1


def test_unknown_task_is_reported(tmp_path):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train_path.write_text(
        json.dumps({"task_id": "other_v1", "prompt": "p", "response": "r"}) + "\n",
        encoding="utf-8",
    )
    val_path.write_text("", encoding="utf-8")

    _, _, problems = ts.load_splits(
        train_path, val_path, {"cli_helper_v1": ts.RowValidator(load_task_config())}
    )

    assert any("unknown_task" in problem for problem in problems)


def test_run_training_uses_injected_backend(tmp_path):
    plan = ts.TrainingPlan("base", tmp_path / "out", 1, 42, 2, 1, "cli_helper_v1")
    calls = []
    backend = lambda p, tr, va: calls.append((p, len(tr), len(va)))

    ts.run_training(plan, [{"prompt": "a"}], [{"prompt": "b"}], backend)

    assert calls == [(plan, 1, 1)]


def test_run_training_rejects_empty_splits(tmp_path):
    plan = ts.TrainingPlan("base", tmp_path / "out", 1, 42, 0, 0, "cli_helper_v1")
    try:
        ts.run_training(plan, [], [], lambda *_: None)
    except ValueError:
        pass
    else:
        raise AssertionError("empty splits should be rejected")

def test_resolve_student_precedence():
    import argparse

    from weightless.task_schema import load_student_registry

    registry = load_student_registry()

    args = argparse.Namespace(base_model=None, student_model=None)
    model_id, entry = ts.resolve_student(args, registry)
    assert model_id == registry.students[registry.default].model_id
    assert entry is registry.students[registry.default]

    args = argparse.Namespace(base_model=None, student_model="smollm2-360m-instruct")
    model_id, entry = ts.resolve_student(args, registry)
    assert model_id == "HuggingFaceTB/SmolLM2-360M-Instruct"
    assert entry.params_b == pytest.approx(0.36)

    args = argparse.Namespace(base_model="local/base", student_model="smollm2-360m-instruct")
    assert ts.resolve_student(args, registry) == ("local/base", None)


def test_resolve_student_rejects_unknown_name():
    import argparse

    from weightless.task_schema import load_student_registry

    args = argparse.Namespace(base_model=None, student_model="does-not-exist")
    with pytest.raises(KeyError, match="unknown student model"):
        ts.resolve_student(args, load_student_registry())


def test_dry_run_uses_registry_student(tmp_path, capsys):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["prompt one", "prompt two"])
    write_split(val_path, ["prompt three"])

    code = ts.main(
        [
            "--train-data", str(train_path),
            "--val-data", str(val_path),
            "--student-model", "smollm2-360m-instruct",
            "--output-dir", str(tmp_path / "student"),
            "--dry-run",
        ]
    )
    printed = capsys.readouterr().out
    plan = json.loads(printed[printed.index("{"):])

    assert code == 0
    assert plan["base_model"] == "HuggingFaceTB/SmolLM2-360M-Instruct"
    assert plan["max_seq_len"] == 256

def test_training_arguments_choose_supported_eval_key():
    class OldArgs:
        __dataclass_fields__: ClassVar = {"evaluation_strategy": object()}

    class NewArgs:
        __dataclass_fields__: ClassVar = {"eval_strategy": object()}

    assert ts.detect_eval_strategy_field(OldArgs) == "evaluation_strategy"
    assert ts.detect_eval_strategy_field(NewArgs) == "eval_strategy"


def test_build_training_kwargs_sets_eval_and_checkpointing(tmp_path):
    plan = ts.TrainingPlan("base", tmp_path / "out", 2, 42, 2, 1, "cli_helper_v1")

    kwargs = ts.build_training_kwargs(plan, use_cpu=True, eval_key="eval_strategy")

    assert kwargs["eval_strategy"] == "epoch"
    assert kwargs["save_strategy"] == "epoch"
    assert kwargs["save_total_limit"] == 1
    assert kwargs["load_best_model_at_end"] is True
    assert kwargs["metric_for_best_model"] == "eval_loss"
    assert kwargs["greater_is_better"] is False
    assert kwargs["use_cpu"] is True
    assert kwargs["seed"] == 42


def test_collect_metrics_summarizes_history():
    history = [
        {"loss": 1.5, "epoch": 1},
        {"eval_loss": 1.2, "epoch": 1},
        {"loss": 0.9, "epoch": 2},
        {"eval_loss": 0.8, "epoch": 2},
    ]

    metrics = ts.collect_metrics(history, {"eval_loss": 0.75})

    assert metrics["train_loss_last"] == 0.9
    assert metrics["train_steps_logged"] == 2
    assert metrics["eval_loss_history"] == [1.2, 0.8]
    assert metrics["eval_loss_final"] == 0.75
    assert metrics["epochs_completed"] == 2


def test_collect_metrics_reads_the_final_train_loss_summary():
    history = [
        {"loss": 2.0, "epoch": 0.5, "step": 2},
        {"eval_loss": 1.5, "epoch": 1.0, "step": 4},
        {"train_runtime": 1.0, "train_loss": 1.2, "epoch": 1.0},
    ]

    metrics = ts.collect_metrics(history, {"eval_loss": 1.5})

    assert metrics["train_loss_last"] == 1.2
    assert metrics["generalization_gap"] is not None


def test_collect_metrics_handles_empty_history():
    metrics = ts.collect_metrics([], {})
    assert metrics["train_loss_last"] is None
    assert metrics["eval_loss_final"] is None
    assert metrics["epochs_completed"] == 0


def test_collect_metrics_keeps_full_histories():
    history = [
        {"step": 1, "loss": 1.5, "epoch": 1},
        {"step": 2, "eval_loss": 1.2, "epoch": 1},
        {"step": 3, "loss": 0.9, "epoch": 2},
        {"step": 4, "eval_loss": 0.8, "epoch": 2},
    ]

    metrics = ts.collect_metrics(history, {"eval_loss": 0.75})

    assert metrics["train_loss_history"] == [
        {"step": 1, "epoch": 1, "loss": 1.5},
        {"step": 3, "epoch": 2, "loss": 0.9},
    ]
    assert metrics["eval_loss_curve"][-1] == {
        "step": 4,
        "epoch": 2,
        "eval_loss": 0.8,
    }
    assert metrics["eval_perplexity"] == pytest.approx(math.exp(0.75))


def test_dry_run_carries_training_knobs(tmp_path, capsys):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["prompt one"])
    write_split(val_path, ["prompt two"])

    code = ts.main(
        [
            "--train-data", str(train_path),
            "--val-data", str(val_path),
            "--output-dir", str(tmp_path / "student"),
            "--base-model", "local-base",
            "--max-seq-len", "128",
            "--batch-size", "2",
            "--gradient-accumulation-steps", "3",
            "--learning-rate", "0.0001",
            "--dry-run",
        ]
    )

    assert code == 0
    printed = capsys.readouterr().out
    plan = json.loads(printed[printed.index("{"):])
    assert plan["max_seq_len"] == 128
    assert plan["batch_size"] == 2
    assert plan["gradient_accumulation_steps"] == 3
    assert plan["learning_rate"] == pytest.approx(0.0001)


@pytest.mark.parametrize(
    "extra",
    [
        ["--epochs", "0"],
        ["--max-seq-len", "4"],
        ["--batch-size", "0"],
        ["--gradient-accumulation-steps", "0"],
        ["--learning-rate", "0"],
    ],
)
def test_cli_rejects_invalid_knobs(tmp_path, extra):
    with pytest.raises(SystemExit):
        ts.main(
            [
                "--train-data", str(tmp_path / "train.jsonl"),
                "--val-data", str(tmp_path / "val.jsonl"),
                "--output-dir", str(tmp_path / "student"),
                *extra,
            ]
        )

def test_main_reports_backend_error_cleanly(tmp_path, capsys, monkeypatch):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["prompt one"])
    write_split(val_path, ["prompt two"])

    def broken(plan, train_rows, val_rows):
        raise ts.TrainingBackendError("pip install peft")

    monkeypatch.setattr(ts, "run_training", broken)
    code = ts.main(
        [
            "--train-data", str(train_path),
            "--val-data", str(val_path),
            "--output-dir", str(tmp_path / "student"),
            "--allow-c-drive",
        ]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "pip install peft" in captured.err
    assert "Traceback" not in captured.err


def test_a_c_output_dir_fails_a_real_run(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        ts.main(
            [
                "--train-data", str(tmp_path / "train.jsonl"),
                "--val-data", str(tmp_path / "val.jsonl"),
                "--output-dir", r"C:\temp\student",
            ]
        )

    assert exc.value.code == 2
    assert "routed to C:" in capsys.readouterr().err


def test_a_c_output_dir_is_labelled_in_dry_run(tmp_path, capsys):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["prompt one"])
    write_split(val_path, ["prompt two"])

    code = ts.main(
        [
            "--train-data", str(train_path),
            "--val-data", str(val_path),
            "--output-dir", r"C:\temp\student",
            "--dry-run",
        ]
    )

    assert code == 0
    assert "dry-run: C:" in capsys.readouterr().err


def test_c_dataset_inputs_are_part_of_the_path_policy():
    args = ts.build_parser().parse_args(
        [
            "--train-data", r"C:\data\train.jsonl",
            "--val-data", r"C:\data\val.jsonl",
            "--output-dir", r"D:\Weightless\v0.1.0\build\student",
        ]
    )

    problems = ts.path_policy_problems(args)

    assert len(problems) == 2
    assert all("routed to C:" in problem for problem in problems)


@pytest.mark.skipif(
    os.name != "nt", reason="an absolute C: dataset path only exists on Windows"
)
def test_a_c_dataset_input_is_labelled_in_dry_run(tmp_path, capsys):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["prompt one"])
    write_split(val_path, ["prompt two"])

    code = ts.main(
        [
            "--train-data", str(train_path),
            "--val-data", str(val_path),
            "--output-dir", r"D:\Weightless\v0.1.0\build\student",
            "--dry-run",
        ]
    )

    assert code == 0
    assert "train.jsonl" in capsys.readouterr().err


def test_a_missing_split_reports_a_clear_error(tmp_path, capsys):
    code = ts.main(
        [
            "--train-data", str(tmp_path / "missing.jsonl"),
            "--val-data", str(tmp_path / "val.jsonl"),
            "--output-dir", str(tmp_path / "student"),
            "--dry-run",
        ]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "train split not found" in captured.err
    assert "Traceback" not in captured.err


def test_the_real_gitignore_ignores_weights_and_run_dirs():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    for pattern in ("*.gguf", "*.safetensors", "*.bin", "*.pt", "runs/", "artifacts/"):
        assert pattern in text.splitlines()

def test_build_example_keeps_target_tokens_when_prompt_is_long():
    example = ts.build_example(list(range(20)), [100, 101, 102], eos_id=2, max_seq_len=6)
    assert len(example["input_ids"]) == 6
    assert example["labels"][-4:] == [100, 101, 102, 2]
    assert any(label != -100 for label in example["labels"])


def test_build_example_truncates_target_when_it_exceeds_max():
    example = ts.build_example([1], list(range(10)), eos_id=2, max_seq_len=4)
    assert example["input_ids"] == [0, 1, 2, 3]
    assert example["labels"] == [0, 1, 2, 3]


def test_build_example_without_targets_keeps_a_label():
    example = ts.build_example([1, 2, 3], [], None, max_seq_len=4)

    assert len(example["input_ids"]) <= 4
    assert any(label != -100 for label in example["labels"])


def make_plan() -> ts.TrainingPlan:
    return ts.TrainingPlan(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        output_dir=Path("out"),
        epochs=1,
        seed=42,
        train_rows=10,
        val_rows=2,
        task_id="cli_helper_v1",
    )


def test_a_training_manifest_records_lora_settings():
    payload = make_plan().to_dict()

    assert ts.validate_training_manifest(payload) == []
    assert payload["lora_r"] == ts.DEFAULT_LORA_R
    assert payload["lora_alpha"] == ts.DEFAULT_LORA_ALPHA
    assert payload["base_model"] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_a_training_manifest_missing_lora_settings_is_flagged():
    payload = make_plan().to_dict()
    del payload["lora_r"]
    payload["learning_rate"] = 0

    problems = ts.validate_training_manifest(payload)

    assert "missing field: lora_r" in problems
    assert any("learning_rate" in problem for problem in problems)


def test_d_paths_pass_the_training_policy():
    args = ts.build_parser().parse_args(
        [
            "--train-data", r"D:\Weightless\v0.1.0\build\train.jsonl",
            "--val-data", r"D:\Weightless\v0.1.0\build\val.jsonl",
            "--output-dir", r"D:\Weightless\v0.1.0\build\student",
        ]
    )

    assert ts.path_policy_problems(args) == []
