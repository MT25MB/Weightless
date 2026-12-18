#!/usr/bin/env python3
"""Filter the three task datasets and write clean train/val JSONL splits.

One raw JSONL per task (default: data/raw/<config stem>.jsonl) is checked with
the same deterministic verifier as filter_data.py. Per-task clean and rejected
files, rejection reasons and a seeded train/val split land under --out-dir.

Usage:
    python scripts/build_dataset.py --raw-dir data/raw --out-dir data/dataset
    python scripts/build_dataset.py --task-config configs/tasks/cli_helper.yaml \
        --raw-dir data/raw --val-ratio 0.2
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import DEDUP_REASONS, RowValidator, filter_rows
from weightless.task_schema import TaskConfig, load_task_config

DEFAULT_TASK_CONFIGS = (
    REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml",
    REPO_ROOT / "configs" / "tasks" / "json_formatter.yaml",
    REPO_ROOT / "configs" / "tasks" / "regex_builder.yaml",
)
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_OUT_DIR = Path("data/dataset")
DEFAULT_SEED = 42
DEFAULT_VAL_RATIO = 0.1


@dataclass
class TaskSummary:
    task_id: str
    source: str
    total: int
    kept: int
    rejected: int
    reasons: dict[str, int]
    dedup: dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)

    def line(self) -> str:
        detail = (
            ", ".join(f"{reason}={count}" for reason, count in self.reasons.items())
            or "none"
        )
        line = f"{self.task_id}: kept={self.kept} rejected={self.rejected} ({detail})"
        duplicates = ", ".join(
            f"{reason}={count}" for reason, count in self.dedup.items() if count
        )
        if duplicates:
            line += f" | dedup: {duplicates}"
        return line


def read_jsonl(path: Path) -> tuple[list[dict], list[dict]]:
    """Read rows, turning malformed lines into rejected entries."""
    rows: list[dict] = []
    invalid: list[dict] = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            invalid.append(
                {"line": number, "raw": line, "reject_reason": "invalid_json"}
            )
            continue
        rows.append(row)
    return rows, invalid


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_dataset(
    rows: list[dict],
    seed: int = DEFAULT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> tuple[list[dict], list[dict]]:
    """Shuffle deterministically and cut a validation share.

    At least one row goes to validation when there are two or more rows, so a
    small smoke dataset still produces a usable val split.
    """
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be in [0, 1)")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 2 or val_ratio == 0:
        return shuffled, []
    val_count = max(1, round(len(shuffled) * val_ratio))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def process_task(
    config: TaskConfig, raw_path: Path, *, dedupe_outputs: bool = False
) -> tuple[list[dict], list[dict], TaskSummary]:
    rows, invalid = read_jsonl(raw_path)
    accepted, rejected = filter_rows(
        rows, RowValidator(config, dedupe_outputs=dedupe_outputs)
    )
    rejected = invalid + rejected
    reasons = Counter(str(row.get("reject_reason", "unknown")) for row in rejected)
    summary = TaskSummary(
        task_id=config.task_id,
        source=str(raw_path),
        total=len(rows) + len(invalid),
        kept=len(accepted),
        rejected=len(rejected),
        reasons=dict(sorted(reasons.items())),
        dedup={reason: reasons.get(reason, 0) for reason in DEDUP_REASONS},
    )
    return accepted, rejected, summary


def validate_splits(
    train_rows: list[dict], val_rows: list[dict], configs: list[TaskConfig]
) -> dict:
    """Re-validate both splits with one shared validator per task.

    Train is checked before validation, so a prompt repeated across splits is
    counted as a rejection in validation rather than silently trained on.
    """
    validators = {config.task_id: RowValidator(config) for config in configs}
    payload: dict[str, dict] = {}
    for name, rows in (("train", train_rows), ("val", val_rows)):
        reasons: Counter[str] = Counter()
        kept = 0
        for row in rows:
            if not isinstance(row, dict):
                reason = "invalid_row"
            else:
                task_id = row.get("task_id")
                validator = validators.get(task_id) if isinstance(task_id, str) else None
                reason = "unknown_task" if validator is None else validator.validate(row)
            if reason is None:
                kept += 1
            else:
                reasons[reason] += 1
        payload[name] = {
            "rows": len(rows),
            "kept": kept,
            "rejected": len(rows) - kept,
            "reasons": dict(sorted(reasons.items())),
        }
    return payload


def build_dataset(
    task_configs: list[Path],
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    seed: int = DEFAULT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
    dedupe_outputs: bool = False,
    dry_run: bool = False,
) -> dict:
    """Filter every task, then write clean files and a combined train/val split."""
    summaries: list[TaskSummary] = []
    clean_rows: list[dict] = []
    configs: list[TaskConfig] = []
    for config_path in task_configs:
        config = load_task_config(config_path)
        configs.append(config)
        raw_path = raw_dir / f"{config_path.stem}.jsonl"
        if not raw_path.is_file():
            raise FileNotFoundError(f"raw data not found: {raw_path}")
        accepted, rejected, summary = process_task(
            config, raw_path, dedupe_outputs=dedupe_outputs
        )
        summaries.append(summary)
        clean_rows.extend(accepted)
        if not dry_run:
            write_jsonl(out_dir / "clean" / f"{config.task_id}.jsonl", accepted)
            write_jsonl(out_dir / "rejected" / f"{config.task_id}.jsonl", rejected)

    train_rows, val_rows = split_dataset(clean_rows, seed, val_ratio)
    payload = {
        "seed": seed,
        "val_ratio": val_ratio,
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "tasks": [summary.to_dict() for summary in summaries],
        "totals": {
            "total": sum(summary.total for summary in summaries),
            "kept": sum(summary.kept for summary in summaries),
            "rejected": sum(summary.rejected for summary in summaries),
        },
        "splits": {"train": len(train_rows), "val": len(val_rows)},
        "split_validation": validate_splits(train_rows, val_rows, configs),
    }
    if not dry_run:
        write_jsonl(out_dir / "train.jsonl", train_rows)
        write_jsonl(out_dir / "val.jsonl", val_rows)
        (out_dir / "dataset_summary.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Filter task datasets and write train/val splits."
    )
    parser.add_argument(
        "--task-config",
        action="append",
        default=[],
        type=Path,
        help="task config, repeatable (default: the three shipped tasks)",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument(
        "--dedupe-outputs",
        action="store_true",
        help="also reject an exactly repeated response",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report counts without writing files"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configs = args.task_config or list(DEFAULT_TASK_CONFIGS)
    try:
        payload = build_dataset(
            configs,
            args.raw_dir,
            args.out_dir,
            seed=args.seed,
            val_ratio=args.val_ratio,
            dedupe_outputs=args.dedupe_outputs,
            dry_run=args.dry_run,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for task in payload["tasks"]:
        summary = TaskSummary(**task)
        print(summary.line())
    totals = payload["totals"]
    print(f"totals: kept={totals['kept']} rejected={totals['rejected']}")
    for name, stats in payload["split_validation"].items():
        detail = (
            ", ".join(f"{reason}={count}" for reason, count in stats["reasons"].items())
            or "none"
        )
        print(
            f"split[{name}]: rows={stats['rows']} kept={stats['kept']} "
            f"rejected={stats['rejected']} ({detail})"
        )
    if args.dry_run:
        print("[dry-run] no files written")
    else:
        print(
            f"splits: train={payload['splits']['train']} "
            f"val={payload['splits']['val']} -> {args.out_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
