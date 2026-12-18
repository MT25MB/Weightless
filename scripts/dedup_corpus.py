#!/usr/bin/env python3
"""Deduplicate task corpora and score example formatting quality.

Removes exact and normalized duplicates per task, strips think blocks before
comparison, quarantines any row whose prompt or target overlaps the val/eval
splits, and reports a formatting-quality score. Outputs default to D:.

Usage:
    python scripts/dedup_corpus.py --dry-run
    python scripts/dedup_corpus.py --tasks cli_helper,json_formatter
    python scripts/dedup_corpus.py `
        --input-dir D:/Weightless/v0.1.0/data/raw/all-v6 `
        --val D:/Weightless/v0.1.0/data/dataset-v6/val.jsonl `
        --eval D:/Weightless/v0.1.0/data/seeds/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator, normalize_prompt
from scripts.generate_data import strip_think_tags
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_INPUT_DIR = Path(r"D:\Weightless\v0.1.0\data\raw\all-v6")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\data\deduped")
DEFAULT_VAL = Path(r"D:\Weightless\v0.1.0\data\dataset-v6\val.jsonl")
DEFAULT_EVAL = Path(r"D:\Weightless\v0.1.0\data\seeds\eval.jsonl")


def clean(text: object) -> str:
    """Strip reasoning blocks, then normalize for comparison."""
    if not isinstance(text, str):
        return ""
    return normalize_prompt(strip_think_tags(text))


def formatting_quality(row: dict, config) -> dict:
    """Deterministic 0-1 quality score for one example's formatting."""
    response = str(row.get("response", ""))
    rules = config.validation
    components = {
        "verifier": 0.5
        if RowValidator(config, dedupe=False).validate({**row, "response": response})
        is None
        else 0.0,
        "single_line": 0.15 if "\n" not in response.strip() else 0.0,
        "no_fence_or_backtick": 0.15
        if not any(marker in response for marker in ("```", "~~~", "`"))
        else 0.0,
        "within_half_length": 0.1 if len(response) <= rules.max_chars / 2 else 0.0,
        "prompt_present": 0.1 if str(row.get("prompt", "")).strip() else 0.0,
    }
    return {"score": round(sum(components.values()), 3), "components": components}


def protected_sets(paths: list[Path]) -> dict[str, dict[str, set[str]]]:
    """Normalized prompt/target sets per task from val/eval files."""
    protected: dict[str, dict[str, set[str]]] = {}
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, RecursionError):
                continue
            if not isinstance(row, dict):
                continue
            task_id = str(row.get("task_id") or "")
            entry = protected.setdefault(task_id, {"prompt": set(), "target": set()})
            entry["prompt"].add(clean(row.get("prompt")))
            entry["target"].add(clean(row.get("response")))
    return protected


def dedup_rows(
    rows: list[dict], config, protected: dict[str, dict[str, set[str]]] | None = None
) -> dict:
    """Split rows into kept, quarantined and duplicate buckets."""
    protected = protected or {}
    guard = protected.get(config.task_id, {"prompt": set(), "target": set()})
    seen_prompts: set[str] = set()
    seen_targets: set[str] = set()
    kept: list[dict] = []
    quarantined: list[dict] = []
    duplicates: dict[str, int] = {}
    quality: list[float] = []

    for row in rows:
        if not isinstance(row, dict):
            duplicates["invalid_row"] = duplicates.get("invalid_row", 0) + 1
            continue
        prompt = clean(row.get("prompt"))
        target = clean(row.get("response"))
        if not prompt or not target:
            duplicates["empty_after_cleaning"] = (
                duplicates.get("empty_after_cleaning", 0) + 1
            )
            continue
        if prompt in guard["prompt"] or target in guard["target"]:
            quarantined.append({**row, "quarantine_reason": "split_overlap"})
            continue
        if prompt in seen_prompts:
            duplicates["duplicate_prompt"] = duplicates.get("duplicate_prompt", 0) + 1
            continue
        if target in seen_targets:
            duplicates["duplicate_target"] = duplicates.get("duplicate_target", 0) + 1
            continue
        seen_prompts.add(prompt)
        seen_targets.add(target)
        kept.append(row)
        quality.append(formatting_quality(row, config)["score"])

    return {
        "kept": kept,
        "quarantined": quarantined,
        "duplicates": duplicates,
        "mean_quality": round(sum(quality) / len(quality), 3) if quality else 0.0,
    }


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, RecursionError):
            continue
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deduplicate task corpora and score example formatting."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    guard = protected_sets([args.val, args.eval])
    summary: dict[str, dict] = {}
    runs: dict[str, dict] = {}
    for task in tasks:
        input_path = args.input_dir / f"{task}.jsonl"
        if not input_path.is_file():
            summary[task] = {"input": 0, "note": f"missing {input_path}"}
            continue
        rows = read_jsonl(input_path)
        config = load_task_config(TASKS_DIR / f"{task}.yaml")
        result = dedup_rows(rows, config, guard)
        runs[task] = result
        summary[task] = {
            "input": len(rows),
            "kept": len(result["kept"]),
            "quarantined": len(result["quarantined"]),
            "duplicates": result["duplicates"],
            "mean_quality": result["mean_quality"],
        }
    if args.dry_run:
        print("[dry-run] no files written")
        print(json.dumps(summary, indent=2))
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task, result in runs.items():
        write_jsonl(args.output_dir / f"{task}.deduped.jsonl", result["kept"])
        write_jsonl(args.output_dir / f"{task}.quarantined.jsonl", result["quarantined"])
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output_dir}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
