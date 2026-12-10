#!/usr/bin/env python3
"""Pre/post-export GGUF checks and gatekeeper parity between Q8_0 and Q4_K_M.

Resolves each quant's GGUF under the model directory, checks that it exists and
is non-empty, then runs the same held-out prompts through the deterministic
gatekeeper for both quants and reports where their verdicts differ. Mock and
dry-run need no weights and write nothing.

Usage:
    python scripts/export_and_check_gguf.py --dry-run
    python scripts/export_and_check_gguf.py --mock
    python scripts/export_and_check_gguf.py --quants Q8_0,Q4_K_M --tasks cli_helper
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

from scripts import eval_model as em
from scripts.filter_data import RowValidator, filter_rows
from scripts.generate_data import strip_think_tags
from weightless.router import QUANTS, WeightlessRouter
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_ENDPOINT = "http://localhost:11434"
QUANT_MODELS = {"Q8_0": "weightless-v6-q8", "Q4_K_M": "weightless-v6-q4"}


def parse_list(value: str, allowed: tuple[str, ...], parser) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in items if item not in allowed]
    if unknown:
        parser.error(f"unknown value: {unknown}")
    return items


def resolve_artifacts(
    model_dir: Path, quants: list[str], tasks: list[str]
) -> dict[str, Path | None]:
    """GGUF path per task/quant, or None when it is not on disk."""
    router = WeightlessRouter(home=model_dir)
    resolved: dict[str, Path | None] = {}
    for task in tasks:
        for quant in quants:
            key = f"{task}:{quant}"
            try:
                resolved[key] = router.model_path(task, quant)
            except (FileNotFoundError, ValueError):
                resolved[key] = None
    return resolved


def check_artifacts(resolved: dict[str, Path | None]) -> list[str]:
    """Problems with the resolved artifacts (missing or empty)."""
    problems = []
    for key, path in resolved.items():
        if path is None:
            problems.append(f"{key}: missing")
        elif not path.is_file() or path.stat().st_size == 0:
            problems.append(f"{key}: empty")
    return problems


def load_rows(task: str) -> list[dict]:
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    parsed = [
        json.loads(line)
        for line in (GOLDEN_DIR / f"{task}.jsonl")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line.strip()
    ]
    rows, _ = filter_rows(parsed, RowValidator(config, dedupe=False))
    return rows


def parity(
    rows_by_task: dict[str, list[dict]],
    quants: list[str],
    factory,
) -> dict:
    """Gatekeeper verdicts per quant and where they disagree."""
    report: dict[str, dict] = {}
    for task, rows in rows_by_task.items():
        config = load_task_config(TASKS_DIR / f"{task}.yaml")
        validator = RowValidator(config, dedupe=False)
        verdicts: dict[tuple[str, str], str] = {}
        for quant in quants:
            predict = factory(quant, task)
            for row in rows:
                answer = strip_think_tags(predict(row["prompt"]))
                reason = validator.validate({**row, "response": answer})
                verdicts[(quant, row["prompt"])] = "pass" if reason is None else reason
        differences = []
        for row in rows:
            pair = {quant: verdicts[(quant, row["prompt"])] for quant in quants}
            if len(set(pair.values())) > 1:
                differences.append({"prompt": row["prompt"], "verdicts": pair})
        report[task] = {
            "prompts": len(rows),
            "agree": len(rows) - len(differences),
            "differ": len(differences),
            "differences": differences,
        }
    return report


def mock_factory(rows_by_task: dict[str, list[dict]]):
    """Offline stand-in: every quant echoes each row's reference answer."""
    answers = {
        (task, row["prompt"]): row["response"]
        for task, rows in rows_by_task.items()
        for row in rows
    }
    return lambda quant, task: lambda prompt: answers.get((task, prompt), "")


def live_factory(endpoint: str):
    return lambda quant, task: em.make_http_predictor(
        QUANT_MODELS[quant], endpoint, num_ctx=2048
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check GGUFs and compare gatekeeper verdicts between quants."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--out", type=Path, help="optional JSON report path")
    parser.add_argument("--mock", action="store_true", help="offline deterministic run")
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    quants = parse_list(args.quants, QUANTS, parser)
    tasks = parse_list(args.tasks, TASKS, parser)
    rows_by_task = {task: load_rows(task) for task in tasks}

    if args.dry_run:
        print("[dry-run] no checks executed, no files written")
        print(f"quants: {', '.join(quants)} | tasks: {', '.join(tasks)}")
        print(f"model dir: {args.model_dir}")
        if not args.mock:
            for key, path in resolve_artifacts(args.model_dir, quants, tasks).items():
                print(f"artifact: {key} -> {path or 'missing'}")
        else:
            print("mock: gatekeeper parity runs offline for both quants")
        return 0

    artifacts = {} if args.mock else resolve_artifacts(args.model_dir, quants, tasks)
    problems = check_artifacts(artifacts) if artifacts else []
    if not args.mock and problems:
        # Nothing to compare against: report the missing artifacts, never call the model.
        parity_report: dict = {"skipped": "artifacts missing"}
    else:
        factory = mock_factory(rows_by_task) if args.mock else live_factory(args.endpoint)
        parity_report = parity(rows_by_task, quants, factory)
    report = {
        "mock": args.mock,
        "model_dir": str(args.model_dir),
        "artifacts": {
            key: (
                {"path": str(path), "bytes": path.stat().st_size}
                if path is not None
                else None
            )
            for key, path in artifacts.items()
        },
        "problems": problems,
        "parity": parity_report,
    }
    report["ok"] = not problems
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
