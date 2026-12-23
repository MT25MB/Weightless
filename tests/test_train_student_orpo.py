"""Offline tests for the ORPO loss helpers and the trainer's ORPO gate.

Tensor tests request torch through ``require_torch`` so the non-tensor checks
(settings, triplet loading, manifest, CLI) still run on a torch-free CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import train_student as ts
from weightless import orpo
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "training" / "orpo_qlora_v0_4.json"


def require_torch():
    return pytest.importorskip("torch")


def triplet(**overrides) -> dict:
    row = {
        "task": "cli_helper_v1",
        "prompt": "list log files",
        "chosen": "find . -name '*.log'",
        "rejected": "Here you go: `find . -name '*.log'`",
        "failure_bucket": "wrapper_leak",
    }
    row.update(overrides)
    return row


def write_jsonl(path: Path, *rows: dict) -> Path:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return path


def cli_validator():
    """ORPO loading does its own dedupe, so the row validator does not."""
    return ts.RowValidator(load_task_config(), dedupe=False)


# --- orpo_example -------------------------------------------------------


def test_build_orpo_example_masks_prompt_and_keeps_both_completions():
    example = orpo.build_orpo_example([10, 11], [20], [30, 31], eos_id=2, max_seq_len=16)

    assert example["input_ids"] == [10, 11, 20, 2]
    assert example["labels"] == [-100, -100, 20, 2]
    assert example["rejected_input_ids"] == [10, 11, 30, 31, 2]
    assert example["rejected_labels"] == [-100, -100, 30, 31, 2]
    assert example["attention_mask"] == [1, 1, 1, 1]
    assert example["rejected_attention_mask"] == [1, 1, 1, 1, 1]


def test_build_orpo_example_trims_prompt_not_completions():
    example = orpo.build_orpo_example(
        list(range(6)), [20, 21], [30, 31], eos_id=2, max_seq_len=10
    )

    # 10 - (3 + 3) leaves 4 prompt tokens: the last four, dropped from the left.
    assert example["input_ids"][:4] == [2, 3, 4, 5]
    assert example["labels"][:4] == [-100] * 4
    assert example["labels"][4:] == [20, 21, 2]
    assert example["rejected_labels"][4:] == [30, 31, 2]


def test_build_orpo_example_rejects_oversized_completions():
    with pytest.raises(ValueError, match="do not fit"):
        orpo.build_orpo_example([1, 2, 3], [20, 21], [30, 31], eos_id=2, max_seq_len=5)


def test_build_orpo_example_rejects_an_empty_completion():
    with pytest.raises(ValueError, match="at least one target token"):
        orpo.build_orpo_example([1], [], [30], eos_id=2, max_seq_len=16)


# --- collate ------------------------------------------------------------


def test_collate_orpo_pads_both_sides():
    torch = require_torch()
    batch = [
        {
            "input_ids": [1, 2],
            "labels": [-100, 2],
            "attention_mask": [1, 1],
            "rejected_input_ids": [1, 2, 3],
            "rejected_labels": [-100, 2, 3],
            "rejected_attention_mask": [1, 1, 1],
        },
        {
            "input_ids": [4],
            "labels": [4],
            "attention_mask": [1],
            "rejected_input_ids": [4, 5],
            "rejected_labels": [-100, 5],
            "rejected_attention_mask": [1, 1],
        },
    ]

    collated = orpo.collate_orpo(batch)

    for value in collated.values():
        assert value.dtype == torch.long
        assert value.shape == (2, 3)
    assert collated["input_ids"].tolist() == [[1, 2, 0], [4, 0, 0]]
    assert collated["labels"].tolist() == [[-100, 2, -100], [4, -100, -100]]
    assert collated["attention_mask"].tolist() == [[1, 1, 0], [1, 0, 0]]
    assert collated["rejected_input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert collated["rejected_labels"].tolist() == [[-100, 2, 3], [-100, 5, -100]]


# --- log-probabilities --------------------------------------------------


def test_completion_logprobs_masks_prompt_and_padding():
    torch = require_torch()
    logits = torch.tensor(
        [
            [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                [0.7, 0.8, 0.9],
                [1.0, 1.1, 1.2],
            ]
        ]
    )
    labels = torch.tensor([[-100, 1, 2, -100]])

    value = orpo.completion_logprobs(logits, labels)[0]

    expected = (
        torch.log_softmax(logits[0, 0], -1)[1]
        + torch.log_softmax(logits[0, 1], -1)[2]
    ) / 2
    assert float(value) == pytest.approx(float(expected))
    mutated = logits.clone()
    mutated[0, 2, 0] = 99.0
    mutated[0, 3, 0] = -99.0
    assert float(orpo.completion_logprobs(mutated, labels)[0]) == pytest.approx(
        float(expected)
    )


def test_completion_logprobs_all_masked_is_zero():
    torch = require_torch()
    logits = torch.zeros(1, 3, 4)
    labels = torch.full((1, 3), -100)

    assert float(orpo.completion_logprobs(logits, labels)[0]) == 0.0


# --- loss ---------------------------------------------------------------


def test_compute_orpo_loss_is_finite_with_a_positive_margin():
    torch = require_torch()
    chosen = torch.tensor([-0.4, -0.8])
    rejected = torch.tensor([-1.5, -1.9])

    loss, metrics = orpo.compute_orpo_loss(chosen, rejected, beta=0.1)

    assert torch.isfinite(loss)
    assert float(metrics["sft_loss"]) == pytest.approx(0.6)
    assert float(metrics["preference_margin"]) > 0
    assert float(loss) > float(metrics["sft_loss"])


def test_compute_orpo_loss_with_zero_beta_is_sft_only():
    torch = require_torch()
    chosen = torch.tensor([-0.4, -0.8])
    rejected = torch.tensor([-1.5, -1.9])

    loss, metrics = orpo.compute_orpo_loss(chosen, rejected, beta=0.0)

    assert float(loss) == float(metrics["sft_loss"]) == pytest.approx(0.6)


def test_compute_orpo_loss_gradients_flow_with_the_right_sign():
    torch = require_torch()
    chosen = torch.tensor([-0.4], requires_grad=True)
    rejected = torch.tensor([-1.5], requires_grad=True)

    loss, _ = orpo.compute_orpo_loss(chosen, rejected, beta=0.1)
    loss.backward()

    assert chosen.grad is not None and rejected.grad is not None
    assert torch.isfinite(chosen.grad) and torch.isfinite(rejected.grad)
    assert float(chosen.grad) < 0
    assert float(rejected.grad) > 0


def test_one_sgd_step_widens_the_margin():
    torch = require_torch()
    chosen = torch.tensor([-0.4], requires_grad=True)
    rejected = torch.tensor([-1.5], requires_grad=True)
    optimizer = torch.optim.SGD([chosen, rejected], lr=0.1)
    before = float((chosen - rejected).detach())

    loss, _ = orpo.compute_orpo_loss(chosen, rejected, beta=0.1)
    loss.backward()
    optimizer.step()

    assert float((chosen - rejected).detach()) > before


def test_compute_orpo_loss_clamps_a_probability_one_input():
    torch = require_torch()

    loss, _ = orpo.compute_orpo_loss(
        torch.tensor([0.0]), torch.tensor([-0.5]), beta=0.1
    )

    assert torch.isfinite(loss)


def test_compute_orpo_loss_rejects_non_finite_inputs():
    torch = require_torch()

    with pytest.raises(ValueError, match="non-finite"):
        orpo.compute_orpo_loss(
            torch.tensor([float("nan")]), torch.tensor([-0.5]), beta=0.1
        )


def test_compute_orpo_loss_rejects_misaligned_inputs():
    torch = require_torch()

    with pytest.raises(ValueError, match="align"):
        orpo.compute_orpo_loss(
            torch.tensor([-0.1]), torch.tensor([-0.2, -0.3]), beta=0.1
        )


def test_gradients_reach_a_trainable_adapter_parameter():
    torch = require_torch()
    torch.manual_seed(0)
    adapter = torch.nn.Linear(2, 3)
    tokens = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    logits = adapter(tokens).unsqueeze(0)
    chosen = orpo.completion_logprobs(
        logits, torch.tensor([[-100, 1, 0, 2]])
    )
    rejected = orpo.completion_logprobs(
        logits, torch.tensor([[-100, 2, 2, 0]])
    )

    loss, _ = orpo.compute_orpo_loss(chosen, rejected, beta=0.1)
    loss.backward()

    assert adapter.weight.grad is not None
    assert bool(torch.isfinite(adapter.weight.grad).all())
    assert float(adapter.weight.grad.abs().sum()) > 0


# --- batch mode and plan ------------------------------------------------


def test_batch_mode_distinguishes_orpo_sft_and_mixed():
    full = {
        "rejected_input_ids": [1],
        "rejected_labels": [1],
        "rejected_attention_mask": [1],
    }

    assert orpo.batch_mode({"input_ids": [1]}) == "sft_only"
    assert orpo.batch_mode({"input_ids": [1], **full}) == "orpo"
    assert orpo.batch_mode({"input_ids": [1], "rejected_input_ids": [1]}) == "mixed"


def test_training_mode_follows_the_plan(tmp_path):
    plan = ts.TrainingPlan("base", tmp_path / "out", 1, 42, 1, 1, "cli_helper_v1")

    assert ts.training_mode(plan) == "sft"
    plan.orpo_beta = 0.1
    assert ts.training_mode(plan) == "orpo"


def test_manifest_records_orpo_beta(tmp_path):
    plan = ts.TrainingPlan("base", tmp_path / "out", 1, 42, 1, 1, "cli_helper_v1")
    assert ts.validate_training_manifest(plan.to_dict()) == []

    plan.orpo_beta = 0.1
    assert ts.validate_training_manifest(plan.to_dict()) == []

    plan.orpo_beta = -0.1
    problems = ts.validate_training_manifest(plan.to_dict())
    assert any("orpo_beta" in problem for problem in problems)


# --- settings and triplet loading --------------------------------------


def test_load_orpo_settings_reads_the_shipped_config():
    settings = ts.load_orpo_settings(CONFIG)

    assert settings.beta == pytest.approx(0.1)
    assert settings.max_seq_len == 1024
    assert settings.answer_budget == 192


def test_load_orpo_settings_rejects_an_invalid_config(tmp_path):
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["sequence"]["max_seq_len"] = 4096
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid ORPO config"):
        ts.load_orpo_settings(path)


def test_load_orpo_splits_accepts_valid_triplets(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", triplet())
    val = write_jsonl(
        tmp_path / "val.jsonl",
        triplet(prompt="show disk usage", chosen="df -h", rejected="Here: `df -h`"),
    )

    train_rows, val_rows, problems = ts.load_orpo_splits(
        train, val, {"cli_helper_v1": cli_validator()}
    )

    assert problems == []
    assert len(train_rows) == 1 and len(val_rows) == 1


def test_load_orpo_splits_allows_multiple_negatives_per_prompt(tmp_path):
    train = write_jsonl(
        tmp_path / "train.jsonl",
        triplet(prompt="list log files", rejected="I can't help with that."),
        triplet(prompt="list log files", rejected="Here: `find . -name '*.log'`"),
    )
    val = write_jsonl(
        tmp_path / "val.jsonl",
        triplet(prompt="show disk usage", chosen="df -h", rejected="Here: `df -h`"),
    )

    train_rows, _, problems = ts.load_orpo_splits(
        train, val, {"cli_helper_v1": cli_validator()}
    )

    assert problems == []
    assert len(train_rows) == 2


def test_load_orpo_splits_rejects_a_prompt_across_splits(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", triplet(prompt="list log files"))
    val = write_jsonl(
        tmp_path / "val.jsonl",
        triplet(prompt="LIST  LOG FILES", rejected="Sorry, cannot assist."),
    )

    _, _, problems = ts.load_orpo_splits(
        train, val, {"cli_helper_v1": cli_validator()}
    )

    assert any("duplicate_prompt_across_splits" in problem for problem in problems)


def test_load_orpo_splits_reports_malformed_rows(tmp_path):
    train = write_jsonl(
        tmp_path / "train.jsonl",
        triplet(chosen="rm -rf /tmp/build"),
        {"task": "cli_helper_v1", "prompt": "p", "chosen": "find ."},
        triplet(prompt="list log files"),
    )
    val = write_jsonl(tmp_path / "val.jsonl", triplet(prompt="LIST  LOG FILES"))

    _, _, problems = ts.load_orpo_splits(
        train, val, {"cli_helper_v1": cli_validator()}
    )

    assert any("chosen: blocked_substring" in problem for problem in problems)
    assert any("rejected must be a non-empty string" in problem for problem in problems)
    assert any("duplicate_prompt" in problem for problem in problems)


# --- CLI ----------------------------------------------------------------


def test_dry_run_with_orpo_config_prints_the_recipe(tmp_path, capsys):
    train = write_jsonl(tmp_path / "train.jsonl", triplet())
    val = write_jsonl(
        tmp_path / "val.jsonl",
        triplet(prompt="show disk usage", chosen="df -h", rejected="Here: `df -h`"),
    )

    code = ts.main(
        [
            "--train-data", str(train),
            "--val-data", str(val),
            "--output-dir", str(tmp_path / "out"),
            "--base-model", "local-base",
            "--orpo-config", str(CONFIG),
            "--dry-run",
        ]
    )

    printed = capsys.readouterr().out
    plan = json.loads(printed[printed.index("{"):])
    assert code == 0
    assert plan["orpo_beta"] == pytest.approx(0.1)
    assert plan["max_seq_len"] == 1024
    assert not (tmp_path / "out").exists()
