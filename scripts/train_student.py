#!/usr/bin/env python3
"""LoRA/SFT fine-tuning of a small local base model on filtered JSONL splits.

Heavy ML packages are imported only when actually training. `--dry-run` is fully
offline: it validates both splits and prints the exact training plan.

Usage:
    python scripts/train_student.py --train-data data/train.jsonl \
        --val-data data/val.jsonl --student-model smollm2-360m-instruct \
        --output-dir runs/student-v1 --epochs 2 --seed 42 --dry-run
    python scripts/train_student.py --train-data data/train.jsonl \
        --val-data data/val.jsonl --base-model Qwen/Qwen2.5-0.5B-Instruct \
        --output-dir runs/student-v1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import validate_training_config as vtc
from scripts.build_orpo_triplets import triplet_problems
from scripts.filter_data import RowValidator, normalize_prompt
from weightless.orpo import (
    REJECTED_KEYS,
    batch_mode,
    build_orpo_example,
    collate_orpo,
    completion_logprobs,
    compute_orpo_loss,
)
from weightless.prompts import format_student_prompt
from weightless.storage import drive_problems
from weightless.task_schema import (
    DEFAULT_STUDENT_CONFIG_PATH,
    DEFAULT_TASK_CONFIG_PATH,
    StudentEntry,
    StudentRegistry,
    load_student_registry,
    load_task_config,
)

DEFAULT_EPOCHS = 2
DEFAULT_SEED = 42
DEFAULT_MAX_SEQ_LEN = 256
DEFAULT_LORA_R = 8
DEFAULT_LORA_ALPHA = 16
DEFAULT_LORA_DROPOUT = 0.05
DEFAULT_LEARNING_RATE = 2e-4
DEFAULT_BATCH_SIZE = 1
DEFAULT_GRAD_ACCUM = 4
MIN_CUDA_VRAM_GB = 2.0

Trainer = Callable[["TrainingPlan", list[dict], list[dict]], None]


class TrainingBackendError(RuntimeError):
    """Raised when optional ML dependencies are unavailable."""


def detect_device(min_vram_gb: float = MIN_CUDA_VRAM_GB) -> str:
    """Prefer CUDA with enough free VRAM, then DirectML, then CPU.

    DirectML is reported for inference; HF Trainer has no reliable DirectML
    backend, so training falls back to CPU (see _default_backend).
    """
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes / 1024**3 >= min_vram_gb:
                return "cuda"
            print(
                f"warning: CUDA has only {free_bytes / 1024**3:.1f} GiB free "
                f"(need {min_vram_gb:.1f}); falling back to CPU",
                file=sys.stderr,
            )
        except (AttributeError, RuntimeError):
            return "cuda"
    try:
        import torch_directml

        if not hasattr(torch_directml, "is_available") or torch_directml.is_available():
            return "directml"
    except ImportError:
        pass
    return "cpu"


@dataclass
class TrainingPlan:
    base_model: str
    output_dir: Path
    epochs: int
    seed: int
    train_rows: int
    val_rows: int
    task_id: str
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    lora_dropout: float = DEFAULT_LORA_DROPOUT
    learning_rate: float = DEFAULT_LEARNING_RATE
    batch_size: int = DEFAULT_BATCH_SIZE
    gradient_accumulation_steps: int = DEFAULT_GRAD_ACCUM
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    device: str = "auto"
    resolved_device: str | None = None
    # None keeps the SFT-only path; a number enables the ORPO objective.
    orpo_beta: float | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data

    def summary_text(self) -> str:
        return (
            f"base_model={self.base_model} train_rows={self.train_rows} "
            f"val_rows={self.val_rows} epochs={self.epochs} seed={self.seed} "
            f"lora_r={self.lora_r} max_seq_len={self.max_seq_len} "
            f"device={self.resolved_device or self.device} output_dir={self.output_dir}"
        )


def training_mode(plan: TrainingPlan) -> str:
    """``orpo`` when the plan carries a beta, else the unchanged SFT path."""
    return "orpo" if plan.orpo_beta is not None else "sft"


def resolve_student(
    args: argparse.Namespace, registry: StudentRegistry
) -> tuple[str, StudentEntry | None]:
    """Pick the student model: --base-model wins, then --student-model, then the default."""
    if args.base_model:
        return args.base_model, None
    name = args.student_model or registry.default
    entry = registry.students.get(name)
    if entry is None:
        raise KeyError(
            f"unknown student model {name!r}; choose from {sorted(registry.students)}"
        )
    return entry.model_id, entry


TRAINING_MANIFEST_FIELDS = (
    "base_model",
    "output_dir",
    "epochs",
    "seed",
    "train_rows",
    "val_rows",
    "task_id",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "learning_rate",
    "batch_size",
    "gradient_accumulation_steps",
    "max_seq_len",
    "device",
    "orpo_beta",
)


def validate_training_manifest(payload: object) -> list[str]:
    """Return schema problems in a training manifest (empty when valid)."""
    if not isinstance(payload, dict):
        return ["manifest is not an object"]
    problems: list[str] = []
    for name in TRAINING_MANIFEST_FIELDS:
        if name not in payload:
            problems.append(f"missing field: {name}")
    for name in ("base_model", "output_dir", "task_id", "device"):
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be a non-empty string")
    for name in (
        "epochs",
        "lora_r",
        "lora_alpha",
        "batch_size",
        "gradient_accumulation_steps",
        "max_seq_len",
    ):
        value = payload.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            problems.append(f"{name} must be a positive integer")
    for name in ("seed", "train_rows", "val_rows"):
        value = payload.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            problems.append(f"{name} must be a non-negative integer")
    for name in ("lora_dropout", "learning_rate"):
        value = payload.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            problems.append(f"{name} must be a non-negative number")
    if payload.get("learning_rate") == 0:
        problems.append("learning_rate must be > 0")
    resolved = payload.get("resolved_device")
    if resolved is not None and not isinstance(resolved, str):
        problems.append("resolved_device must be null or a string")
    orpo_beta = payload.get("orpo_beta")
    if orpo_beta is not None and (
        isinstance(orpo_beta, bool)
        or not isinstance(orpo_beta, (int, float))
        or orpo_beta < 0
    ):
        problems.append("orpo_beta must be null or a non-negative number")
    return problems


@dataclass(frozen=True)
class OrpoSettings:
    """The subset of the ORPO recipe the trainer consumes."""

    beta: float
    max_seq_len: int
    answer_budget: int


def load_orpo_settings(path: Path) -> OrpoSettings:
    """Read and validate the ORPO training config (read-only)."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read ORPO config {path}: {exc}") from exc
    problems = vtc.validate(payload)
    if problems:
        raise ValueError(f"invalid ORPO config {path}: {'; '.join(problems)}")
    try:
        return OrpoSettings(
            beta=float(payload["orpo"]["beta"]),
            max_seq_len=int(payload["sequence"]["max_seq_len"]),
            answer_budget=int(payload["sequence"]["answer_budget"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"ORPO config {path} is missing a required value: {exc}") from exc


def build_example(
    prompt_ids: list[int], target_ids: list[int], eos_id: int | None, max_seq_len: int
) -> dict:
    """Prompt-masked training example.

    Truncation keeps the target tokens: a long prompt loses its head, never the
    answer, so labels are never all -100 (which would give a NaN loss).
    """
    tail = target_ids + ([eos_id] if eos_id is not None else [])
    if not tail:
        # No target and no EOS: keep the final prompt token as the label so
        # the example never has an all -100 (NaN-loss) label row.
        if not prompt_ids:
            raise ValueError("example needs at least one token")
        tail = prompt_ids[-1:]
        prompt_ids = prompt_ids[:-1]
    if len(tail) >= max_seq_len:
        ids = tail[:max_seq_len]
        return {"input_ids": ids, "labels": list(ids)}
    keep_prompt = prompt_ids[-(max_seq_len - len(tail)):]
    return {
        "input_ids": keep_prompt + tail,
        "labels": [-100] * len(keep_prompt) + tail,
    }


def load_splits(
    train_path: Path,
    val_path: Path,
    validators: RowValidator | dict[str, RowValidator],
) -> tuple[list[dict], list[dict], list[str]]:
    """Load and re-validate both splits (dedup across splits).

    A single validator applies to every row. A mapping is selected by the
    row's task_id, so multi-task datasets are checked against their own
    task rules instead of being dropped as mismatched.
    """
    problems: list[str] = []
    splits: list[list[dict]] = []
    if isinstance(validators, RowValidator):
        by_task: dict[str, RowValidator] = {}
        fallback: RowValidator | None = validators
    else:
        by_task = validators
        fallback = None
    for label, path in (("train", train_path), ("val", val_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} split not found: {path}")
        rows: list[dict] = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, RecursionError):
                problems.append(f"{label}:{line_number}: invalid_json")
                continue
            task_id = row.get("task_id") if isinstance(row, dict) else None
            validator = (
                by_task.get(task_id) if isinstance(task_id, str) else None
            ) or fallback
            if validator is None:
                problems.append(f"{label}:{line_number}: unknown_task")
                continue
            reason = validator.validate(row)
            if reason is not None:
                problems.append(f"{label}:{line_number}: {reason}")
                continue
            rows.append(row)
        splits.append(rows)
    return splits[0], splits[1], problems


def load_orpo_splits(
    train_path: Path,
    val_path: Path,
    validators: dict[str, RowValidator],
) -> tuple[list[dict], list[dict], list[str]]:
    """Load ORPO triplets, validating schema, task and the chosen answer.

    Every problem is collected instead of stopping at the first one; the CLI
    treats any problem as fatal when ORPO is explicitly enabled.
    """
    problems: list[str] = []
    splits: list[list[dict]] = []
    seen_pairs: dict[str, str] = {}
    prompt_splits: dict[str, str] = {}
    for label, path in (("train", train_path), ("val", val_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} split not found: {path}")
        rows: list[dict] = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, RecursionError):
                problems.append(f"{label}:{line_number}: invalid_json")
                continue
            schema = triplet_problems(row)
            if schema:
                problems.append(f"{label}:{line_number}: " + "; ".join(schema))
                continue
            validator = validators.get(row["task"])
            if validator is None:
                problems.append(f"{label}:{line_number}: unknown_task")
                continue
            reason = validator.validate(
                {
                    "prompt": row["prompt"],
                    "response": row["chosen"],
                    "task_id": row["task"],
                    "teacher_model": "orpo_triplets",
                }
            )
            if reason is not None:
                problems.append(f"{label}:{line_number}: chosen: {reason}")
                continue
            if normalize_prompt(row["chosen"]) == normalize_prompt(row["rejected"]):
                problems.append(f"{label}:{line_number}: chosen_equals_rejected")
                continue
            prompt_key = normalize_prompt(row["prompt"])
            if prompt_key in prompt_splits and prompt_splits[prompt_key] != label:
                problems.append(
                    f"{label}:{line_number}: duplicate_prompt_across_splits "
                    f"({prompt_splits[prompt_key]})"
                )
                continue
            pair_key = "|".join(
                normalize_prompt(row[field]) for field in ("prompt", "chosen", "rejected")
            )
            if pair_key in seen_pairs:
                problems.append(
                    f"{label}:{line_number}: duplicate_pair ({seen_pairs[pair_key]})"
                )
                continue
            seen_pairs[pair_key] = f"{label}:{line_number}"
            prompt_splits.setdefault(prompt_key, label)
            rows.append(row)
        splits.append(rows)
    return splits[0], splits[1], problems


def detect_eval_strategy_field(training_arguments_cls) -> str:
    """transformers renamed evaluation_strategy to eval_strategy; support both."""
    fields = getattr(training_arguments_cls, "__dataclass_fields__", {})
    return "eval_strategy" if "eval_strategy" in fields else "evaluation_strategy"


def build_training_kwargs(plan: TrainingPlan, use_cpu: bool, eval_key: str) -> dict:
    """TrainingArguments values: evaluate and checkpoint every epoch."""
    return {
        "output_dir": str(plan.output_dir),
        "num_train_epochs": plan.epochs,
        "per_device_train_batch_size": plan.batch_size,
        "gradient_accumulation_steps": plan.gradient_accumulation_steps,
        "learning_rate": plan.learning_rate,
        "seed": plan.seed,
        "logging_steps": 10,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": [],
        "remove_unused_columns": False,
        "use_cpu": use_cpu,
    }


def generalization_summary(
    train_loss: float | None, eval_loss: float | None, threshold: float = 1.0
) -> dict:
    """Compare validation loss with training loss to flag overfitting."""
    gap = (
        None
        if train_loss is None or eval_loss is None
        else round(eval_loss - train_loss, 6)
    )
    return {
        "generalization_gap": gap,
        "overfitting_warning": gap is not None and gap > threshold,
    }


def collect_metrics(log_history: list[dict], eval_metrics: dict) -> dict:
    """Summarize Trainer history into train and validation metrics."""
    train_history = [
        {"step": entry.get("step"), "epoch": entry.get("epoch"), "loss": entry["loss"]}
        for entry in log_history
        if "loss" in entry and "eval_loss" not in entry
    ]
    eval_history = [
        {
            "step": entry.get("step"),
            "epoch": entry.get("epoch"),
            "eval_loss": entry["eval_loss"],
        }
        for entry in log_history
        if "eval_loss" in entry
    ]
    train_losses = [entry["loss"] for entry in train_history]
    # Short runs log no intermediate steps; the final Trainer summary still
    # carries the run's average train loss under "train_loss".
    summary_train_loss = next(
        (
            entry["train_loss"]
            for entry in reversed(log_history)
            if isinstance(entry.get("train_loss"), (int, float))
        ),
        None,
    )
    last_train_loss = (
        summary_train_loss
        if summary_train_loss is not None
        else (train_losses[-1] if train_losses else None)
    )
    eval_losses = [entry["eval_loss"] for entry in eval_history]
    epochs = [entry["epoch"] for entry in log_history if "epoch" in entry]
    final_loss = eval_metrics.get(
        "eval_loss", eval_losses[-1] if eval_losses else None
    )
    return {
        "train_loss_last": last_train_loss,
        "train_loss_history": train_history,
        "train_steps_logged": len(train_losses),
        "eval_loss_history": eval_losses,
        "eval_loss_curve": eval_history,
        "eval_loss_final": final_loss,
        "eval_perplexity": (
            math.exp(final_loss)
            if final_loss is not None and final_loss < 50
            else None
        ),
        "epochs_completed": int(epochs[-1]) if epochs else 0,
        **generalization_summary(last_train_loss, final_loss),
    }


def _default_backend(plan: TrainingPlan, train_rows: list[dict], val_rows: list[dict]) -> None:
    """Causal-LM SFT with LoRA; dependencies are imported lazily."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise TrainingBackendError(
            "real training needs: pip install torch transformers peft accelerate "
            "(CPU works; on Windows AMD add torch-directml for inference). "
            "Use --dry-run to inspect the plan offline."
        ) from exc

    # The LoRA adapter is initialized before Trainer applies TrainingArguments.seed,
    # so seed the process RNG here for a reproducible per-seed adapter.
    torch.manual_seed(plan.seed)

    class CommandDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.examples = []
            for row in rows:
                prompt = format_student_prompt(row["prompt"])
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                target_ids = tokenizer(row["response"], add_special_tokens=False)["input_ids"]
                self.examples.append(
                    build_example(
                        prompt_ids, target_ids, tokenizer.eos_token_id, plan.max_seq_len
                    )
                )

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int) -> dict:
            return {
                key: torch.tensor(value, dtype=torch.long)
                for key, value in self.examples[index].items()
            }

    def collate(batch: list[dict]) -> dict:
        width = max(len(item["input_ids"]) for item in batch)
        ids, labels, mask = [], [], []
        for item in batch:
            pad = width - len(item["input_ids"])
            ids.append(torch.cat([item["input_ids"], torch.full((pad,), 0, dtype=torch.long)]))
            labels.append(torch.cat([item["labels"], torch.full((pad,), -100, dtype=torch.long)]))
            mask.append(
                torch.cat(
                    [
                        torch.ones(len(item["input_ids"]), dtype=torch.long),
                        torch.zeros(pad, dtype=torch.long),
                    ]
                )
            )
        return {
            "input_ids": torch.stack(ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(mask),
        }

    class OrpoCommandDataset(torch.utils.data.Dataset):
        """ORPO triplets: prompt masked, chosen and rejected both tokenized."""

        def __init__(self, rows: list[dict]) -> None:
            self.examples = []
            for row in rows:
                prompt_ids = tokenizer(
                    format_student_prompt(row["prompt"]), add_special_tokens=False
                )["input_ids"]
                chosen_ids = tokenizer(row["chosen"], add_special_tokens=False)["input_ids"]
                rejected_ids = tokenizer(row["rejected"], add_special_tokens=False)["input_ids"]
                self.examples.append(
                    build_orpo_example(
                        prompt_ids,
                        chosen_ids,
                        rejected_ids,
                        tokenizer.eos_token_id,
                        plan.max_seq_len,
                    )
                )

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int) -> dict:
            return self.examples[index]

    class OrpoTrainer(Trainer):
        """ORPO loss from the same weights: no second reference model."""

        def __init__(self, *args, orpo_beta: float = 0.1, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.orpo_beta = orpo_beta

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            mode = batch_mode(inputs)
            if mode == "mixed":
                raise ValueError(
                    "mixed batch: rejected targets must be present on every row or none"
                )
            rejected = None
            if mode == "orpo":
                rejected = {key: inputs.pop(key) for key in REJECTED_KEYS}
            outputs = model(**inputs)
            if rejected is None:
                return (outputs.loss, outputs) if return_outputs else outputs.loss
            chosen_logprobs = completion_logprobs(outputs.logits, inputs["labels"])
            rejected_outputs = model(
                input_ids=rejected["rejected_input_ids"],
                attention_mask=rejected["rejected_attention_mask"],
            )
            rejected_logprobs = completion_logprobs(
                rejected_outputs.logits, rejected["rejected_labels"]
            )
            loss, metrics = compute_orpo_loss(
                chosen_logprobs, rejected_logprobs, self.orpo_beta
            )
            if self.model.training:
                self.log(
                    {f"orpo/{name}": float(value) for name, value in metrics.items()}
                )
            if return_outputs:
                outputs["loss"] = loss
                return loss, outputs
            return loss

    device = plan.device if plan.device != "auto" else detect_device()
    if device == "directml":
        # HF Trainer/accelerate do not provide a DirectML training backend;
        # DirectML is used for inference, training itself runs on CPU.
        print("warning: DirectML detected; training on CPU (usable for inference)", file=sys.stderr)
        device = "cpu"
    plan.resolved_device = device
    use_cpu = device != "cuda"

    tokenizer = AutoTokenizer.from_pretrained(plan.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(plan.base_model)
    if device == "cuda":
        # transformers types from_pretrained as an opaque wrapper; .to is nn.Module.to.
        base_model.to("cuda")  # type: ignore[arg-type]
    model = get_peft_model(
        base_model,
        LoraConfig(
            r=plan.lora_r,
            lora_alpha=plan.lora_alpha,
            lora_dropout=plan.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    args = TrainingArguments(
        **build_training_kwargs(
            plan, use_cpu, detect_eval_strategy_field(TrainingArguments)
        )
    )
    if training_mode(plan) == "orpo":
        trainer = OrpoTrainer(
            model=model,
            args=args,
            train_dataset=OrpoCommandDataset(train_rows),
            eval_dataset=OrpoCommandDataset(val_rows),
            data_collator=collate_orpo,
            orpo_beta=plan.orpo_beta or 0.0,
        )
    else:
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=CommandDataset(train_rows),
            eval_dataset=CommandDataset(val_rows),
            data_collator=collate,
        )
    trainer.train()
    eval_metrics = trainer.evaluate()

    plan.output_dir.mkdir(parents=True, exist_ok=True)
    # save_strategy="epoch" leaves checkpoint-* folders beside the final adapter.
    model.save_pretrained(str(plan.output_dir))
    tokenizer.save_pretrained(plan.output_dir)
    manifest = plan.to_dict()
    manifest_problems = validate_training_manifest(manifest)
    if manifest_problems:
        raise TrainingBackendError(
            f"training manifest failed its own schema: {manifest_problems}"
        )
    (plan.output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    metrics = collect_metrics(list(trainer.state.log_history), eval_metrics)
    metrics["device"] = plan.resolved_device
    # Checkpoint promotion is validation-driven: these record what won.
    metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
    metrics["best_eval_loss"] = trainer.state.best_metric
    if metrics["overfitting_warning"]:
        print(
            "warning: validation loss exceeds training loss by more than 1.0; "
            "check for overfitting",
            file=sys.stderr,
        )
    (plan.output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"training done: train_loss={metrics['train_loss_last']} "
        f"eval_loss={metrics['eval_loss_final']} device={plan.resolved_device}"
    )


def run_training(
    plan: TrainingPlan,
    train_rows: list[dict],
    val_rows: list[dict],
    backend: Trainer | None = None,
) -> None:
    """Execute the plan with an injectable backend (default: PEFT/Transformers)."""
    if not train_rows or not val_rows:
        raise ValueError("training requires at least one valid train row and one val row")
    (backend or _default_backend)(plan, train_rows, val_rows)


def path_policy_problems(args: argparse.Namespace) -> list[str]:
    """Dataset inputs and the adapter output must route to D: on a real run."""
    return (
        drive_problems(args.train_data)
        + drive_problems(args.val_data)
        + drive_problems(args.output_dir)
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA/SFT fine-tune a small base model.")
    parser.add_argument("--train-data", required=True, type=Path, help="filtered train JSONL")
    parser.add_argument("--val-data", required=True, type=Path, help="filtered val JSONL")
    parser.add_argument(
        "--task-config",
        action="append",
        default=[],
        type=Path,
        help="task config, repeatable for multi-task datasets",
    )
    parser.add_argument(
        "--student-config",
        type=Path,
        default=DEFAULT_STUDENT_CONFIG_PATH,
        help="student registry YAML",
    )
    parser.add_argument(
        "--student-model",
        help="registry entry to train (default: the registry's default)",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="direct model id or local path; overrides --student-model",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="adapter output directory")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="override the student registry's max sequence length",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, default=DEFAULT_GRAD_ACCUM
    )
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--orpo-config",
        type=Path,
        default=None,
        help="ORPO/QLoRA training config JSON; enables the ORPO objective",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "directml", "cpu"],
        default="auto",
        help="override automatic CPU/DirectML/CUDA detection",
    )
    parser.add_argument("--dry-run", action="store_true", help="validate splits and print plan only")
    parser.add_argument(
        "--allow-c-drive",
        action="store_true",
        help="permit a C: output path (offline tests only; the storage policy is D:-only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.max_seq_len is not None and args.max_seq_len < 8:
        parser.error("--max-seq-len must be >= 8")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be >= 1")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be > 0")
    if args.orpo_config is not None and not args.orpo_config.is_file():
        parser.error(f"ORPO config not found: {args.orpo_config}")

    path_problems = path_policy_problems(args)
    if path_problems and not args.allow_c_drive:
        if args.dry_run:
            print(
                f"dry-run: {path_problems[0]} allowed (nothing is written)",
                file=sys.stderr,
            )
        else:
            parser.error(
                "; ".join(path_problems)
                + " (heavy datasets and outputs belong on D:\\Weightless\\v0.1.0)"
            )

    configs = (
        [load_task_config(path) for path in args.task_config]
        if args.task_config
        else [load_task_config(DEFAULT_TASK_CONFIG_PATH)]
    )
    registry = load_student_registry(args.student_config)
    try:
        model_id, student = resolve_student(args, registry)
    except KeyError as exc:
        parser.error(str(exc))
    orpo_settings: OrpoSettings | None = None
    if args.orpo_config is not None:
        try:
            orpo_settings = load_orpo_settings(args.orpo_config)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    validators = {config.task_id: RowValidator(config) for config in configs}
    orpo_validators = {
        config.task_id: RowValidator(config, dedupe=False) for config in configs
    }
    try:
        if orpo_settings is not None:
            train_rows, val_rows, problems = load_orpo_splits(
                args.train_data, args.val_data, orpo_validators
            )
        else:
            train_rows, val_rows, problems = load_splits(
                args.train_data, args.val_data, validators
            )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"warning: skipped row {problem}", file=sys.stderr)
    if orpo_settings is not None and problems:
        print(
            "error: ORPO triplets must be well formed; fix the rows above",
            file=sys.stderr,
        )
        return 1
    overlap = sum(1 for problem in problems if "duplicate_" in problem)
    if overlap:
        print(
            f"warning: dropped {overlap} row(s) overlapping an earlier split",
            file=sys.stderr,
        )
    if not train_rows or not val_rows:
        print("error: no valid rows in train and val splits", file=sys.stderr)
        return 1

    plan = TrainingPlan(
        base_model=model_id,
        output_dir=args.output_dir,
        epochs=args.epochs,
        seed=args.seed,
        train_rows=len(train_rows),
        val_rows=len(val_rows),
        task_id=configs[0].task_id if len(configs) == 1 else "multi-task",
        device=args.device,
        max_seq_len=(
            args.max_seq_len
            if args.max_seq_len is not None
            else (
                orpo_settings.max_seq_len
                if orpo_settings is not None
                else (student.max_seq_len if student else DEFAULT_MAX_SEQ_LEN)
            )
        ),
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        orpo_beta=orpo_settings.beta if orpo_settings is not None else None,
    )
    if args.dry_run:
        print("[dry-run] no model files written")
        print(json.dumps(plan.to_dict(), indent=2))
        return 0

    try:
        run_training(plan, train_rows, val_rows)
    except TrainingBackendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(plan.summary_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
