#!/usr/bin/env python3
"""Compile task output rules into machine-readable constraint artifacts.

For each task, emits a deterministic rule document derived from its config
(allow-listed first tokens, blocked substrings, JSON key types, regex cases)
plus the think-strip/context runtime settings. Sample valid and invalid
answers are verified against the gatekeeper before anything is written.
Output defaults to D:.

Usage:
    python scripts/compile_constraints.py --dry-run
    python scripts/compile_constraints.py --tasks cli_helper,json_formatter
    python scripts/compile_constraints.py --output-dir D:/Weightless/v0.1.0/data/constraints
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

from scripts.filter_data import RowValidator
from weightless.task_schema import load_task_config, load_teacher_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\data\constraints")
SCHEMA_VERSION = 1

SAMPLES: dict[str, dict[str, list[str]]] = {
    "cli_helper": {
        "valid": ["mkdir -p build", "find . -type f", "grep -c ERROR app.log"],
        "invalid": ["rm -rf /", "sudo find .", "find .; rm x", "python app.py"],
    },
    "json_formatter": {
        "valid": [
            '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'
        ],
        "invalid": [
            '{"event": "x"}',
            "not json",
            '{"event": 1, "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
        ],
    },
    "regex_builder": {
        "valid": [r"^\d{4}-\d{2}-\d{2}$", r"^[a-z]+@[a-z]+\.[a-z]{2,}$"],
        "invalid": ["[unclosed", "(.*)+", "(a+)+"],
    },
}


def compile_task(task: str) -> dict:
    """Deterministic rule artifact for one task."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    teacher = load_teacher_config()
    rules = config.validation
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": config.task_id,
        "task_type": config.task_type,
        "format": {
            "single_line": rules.single_line,
            "max_chars": rules.max_chars,
            "forbid_backticks": rules.forbid_backticks,
        },
        "blocked_substrings": list(rules.blocked_substrings),
        "allowed_first_tokens": list(rules.allowed_first_tokens),
        "json": {
            "required_keys": list(rules.required_keys),
            "key_types": dict(sorted(rules.key_types.items())),
            "allow_extra_keys": rules.allow_extra_keys,
        },
        "regex": {
            "test_cases": [
                {"input": case.input, "match": case.match}
                for case in rules.test_cases
            ]
        },
        "runtime": {
            "num_ctx": teacher.num_ctx,
            "think_strip": teacher.think_strip,
            "enable_thinking": teacher.enable_thinking,
        },
    }


def verify_samples(task: str, artifact: dict) -> dict:
    """Run the sample answers through the gatekeeper and compare verdicts."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    if artifact["task_id"] != config.task_id:
        raise ValueError(f"{task}: artifact task_id does not match the config")
    results: dict = {"checked": 0, "mismatches": []}
    for expected, answers in SAMPLES[task].items():
        for response in answers:
            row = {
                "task_id": config.task_id,
                "teacher_model": "constraint-compiler",
                "prompt": "sample",
                "response": response,
            }
            reason = validator.validate(row)
            accepted = reason is None
            results["checked"] += 1
            if accepted != (expected == "valid"):
                results["mismatches"].append(
                    {"response": response, "expected": expected, "reason": reason}
                )
    if results["mismatches"]:
        raise ValueError(f"{task}: sample verdicts disagree: {results['mismatches']}")
    return results


def compile_all(tasks: list[str]) -> dict[str, dict]:
    artifacts: dict[str, dict] = {}
    for task in tasks:
        artifact = compile_task(task)
        artifact["sample_check"] = verify_samples(task, artifact)
        artifacts[task] = artifact
    return artifacts


def write_artifacts(output_dir: Path, artifacts: dict[str, dict]) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task, artifact in artifacts.items():
        path = output_dir / f"{task}.constraints.json"
        path.write_text(
            json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        summary[task] = {
            "path": str(path),
            "task_type": artifact["task_type"],
            "checked_samples": artifact["sample_check"]["checked"],
        }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile task output rules into constraint artifacts."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    try:
        artifacts = compile_all(tasks)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("[dry-run] no files written")
        for task, artifact in artifacts.items():
            print(
                f"{task}: task_type={artifact['task_type']} "
                f"samples={artifact['sample_check']['checked']} "
                f"num_ctx={artifact['runtime']['num_ctx']}"
            )
        return 0
    summary = write_artifacts(args.output_dir, artifacts)
    print(f"wrote {args.output_dir}")
    for task, entry in summary.items():
        print(f"{task}: {entry['checked_samples']} samples verified -> {entry['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
