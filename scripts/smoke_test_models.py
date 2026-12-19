#!/usr/bin/env python3
"""Fast fixed-prompt smoke checks across tasks and quants.

Runs one fixed prompt per task against each quant, strips think blocks, and
requires the task gatekeeper to accept the answer. Mock mode is fully
offline; live mode talks to a served Ollama model. Exits non-zero on any
failure and writes no files.

Usage:
    python scripts/smoke_test_models.py --mock
    python scripts/smoke_test_models.py --quants Q8_0 --tasks cli_helper --dry-run
    python scripts/smoke_test_models.py --endpoint http://localhost:11434
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from weightless.router import QUANTS, WeightlessRouter
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder", "sql_query", "shell_pipeline")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_ENDPOINT = "http://localhost:11434"
QUANT_MODELS = {"Q8_0": "weightless-v6-q8", "Q4_K_M": "weightless-v6-q4"}

PROMPTS = {
    "cli_helper": "Find all .log files larger than 100MB modified in the last 7 days",
    "json_formatter": "event=login user=alice ip=10.0.0.5 time=2026-12-05T14:32:00Z",
    "regex_builder": "Matches email addresses like alice@example.com but not plain words",
    "sql_query": "List active users from users",
    "shell_pipeline": "Count the .log files under ./var older than 7 days",
}
MOCK_ANSWERS = {
    "cli_helper": "find . -type f -name '*.log' -size +100M -mtime -7",
    "json_formatter": (
        '{"event": "login", "user": "alice", "ip": "10.0.0.5", '
        '"timestamp": "2026-12-05T14:32:00Z"}'
    ),
    "regex_builder": r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$",
    "sql_query": "select id, email from users where active = true",
    "shell_pipeline": "find ./var -name '*.log' -mtime +7 | wc -l",
}


def parse_list(value: str, allowed: tuple[str, ...], parser) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in items if item not in allowed]
    if unknown:
        parser.error(f"unknown value: {unknown}")
    return items


def mock_predictor(task: str, answers: dict[str, str] | None = None):
    table = MOCK_ANSWERS if answers is None else answers
    return lambda prompt: table[task]


def run_checks(quants, tasks, predict_for, model_dir: Path, *, mock: bool) -> list[dict]:
    """One smoke prompt per task/quant, gated after think stripping."""
    results = []
    router = None if mock else WeightlessRouter(home=model_dir)
    for quant in quants:
        for task in tasks:
            config = load_task_config(TASKS_DIR / f"{task}.yaml")
            artifact = None
            if router is not None:
                try:
                    artifact = router.model_path(task, quant)
                except (FileNotFoundError, ValueError) as exc:
                    results.append(
                        {
                            "quant": quant,
                            "task": task,
                            "ok": False,
                            "reason": str(exc),
                            "output": "",
                        }
                    )
                    continue
            try:
                raw = predict_for(quant, task)(PROMPTS[task])
            except Exception as exc:  # noqa: BLE001 - report, never abort the matrix
                results.append(
                    {
                        "quant": quant,
                        "task": task,
                        "ok": False,
                        "reason": f"predict failed: {exc}",
                        "output": "",
                    }
                )
                continue
            output = strip_think_tags(raw)
            row = {
                "task_id": config.task_id,
                "teacher_model": "smoke",
                "prompt": PROMPTS[task],
                "response": output,
            }
            reason = RowValidator(config, dedupe=False).validate(row)
            results.append(
                {
                    "quant": quant,
                    "task": task,
                    "ok": reason is None,
                    "reason": reason or "pass",
                    "output": output,
                    "artifact": str(artifact) if artifact else None,
                }
            )
    return results


def render(results: list[dict]) -> str:
    lines = []
    for result in results:
        marker = "PASS" if result["ok"] else "FAIL"
        lines.append(
            f"{marker}  {result['quant']:<7} {result['task']:<15} {result['reason']}"
        )
    passed = sum(1 for result in results if result["ok"])
    lines.append(f"smoke: {passed}/{len(results)} passed")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast fixed-prompt smoke checks across tasks and quants."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", help="served model name override")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    quants = parse_list(args.quants, QUANTS, parser)
    tasks = parse_list(args.tasks, TASKS, parser)

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        for quant in quants:
            for task in tasks:
                target = "mock" if args.mock else (args.model or QUANT_MODELS[quant])
                print(f"smoke: {quant}/{task} -> {target}")
        return 0

    if args.mock:
        predict_for = lambda quant, task: mock_predictor(task)
    else:
        predict_for = lambda quant, task: em.make_http_predictor(
            args.model or QUANT_MODELS[quant], args.endpoint, num_ctx=2048
        )
    results = run_checks(quants, tasks, predict_for, args.model_dir, mock=args.mock)
    print(render(results))
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
