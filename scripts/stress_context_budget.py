#!/usr/bin/env python3
"""Stress the context budget: do the gates survive as context fills?

For each task and each context-length tier (a fraction of --target-tokens,
default 2048 - the teacher's num_ctx) this builds a boundary-length prompt
plus a long think block, strips the think block, and re-runs the task
gatekeeper (safe CLI with the mkdir allow-list, strict JSON, valid regex).
It records whether the answer survived stripping intact and whether the gate
still passes.

Only lengths, previews and verdicts are written - never the padded prompt -
so the report stays tiny and lives under D:\\Weightless\\v0.1.0 by default.
--mock never calls a model; live mode asks the served model with the padded
prompt.

Usage:
    python scripts/stress_context_budget.py --dry-run
    python scripts/stress_context_budget.py --mock
    python scripts/stress_context_budget.py --mock --target-tokens 512 --tasks cli_helper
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
from scripts import smoke_test_models as stm
from scripts.estimate_tokens import estimate_text
from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from weightless.task_schema import load_task_config

TASKS = stm.TASKS
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\context-budget")
DEFAULT_TARGET_TOKENS = 2048
DEFAULT_TIER_FRACTIONS = (0.25, 0.5, 0.75, 0.9, 1.0)
DEFAULT_ENDPOINT = "http://localhost:11434"
REPORT_NAME = "context-budget-report.json"
PREVIEW_CHARS = 80
FILLER = (
    "the quick local model reviews the request and keeps the answer short "
    "while the context window fills with harmless repeated words "
)
LT = chr(60)
GT = chr(62)
THINK_OPEN = LT + "think" + GT
THINK_CLOSE = LT + "/think" + GT


def tier_budgets(target_tokens: int, fractions: tuple[float, ...]) -> list[dict]:
    return [
        {"fraction": fraction, "tokens": max(1, round(target_tokens * fraction))}
        for fraction in fractions
    ]


def filler_for(tokens: int) -> str:
    """Deterministic filler text of exactly `tokens` whitespace words."""
    words = FILLER.split()
    return " ".join(words[index % len(words)] for index in range(max(0, tokens)))


def build_case(task: str, prompt_tokens: int, think_tokens: int) -> dict:
    """A padded prompt and a think-wrapped answer for one tier."""
    prompt = (
        "Context: "
        + filler_for(prompt_tokens)
        + "\nRequest: "
        + stm.PROMPTS[task]
    )
    raw = THINK_OPEN + " " + filler_for(think_tokens) + " " + THINK_CLOSE + stm.MOCK_ANSWERS[task]
    return {"prompt": prompt, "raw": raw}


def gate_reason(task: str, answer: str) -> str | None:
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    return RowValidator(config, dedupe=False).validate(
        {
            "task_id": config.task_id,
            "teacher_model": "context-stress",
            "prompt": "stress",
            "response": answer,
        }
    )


def run_case(task: str, tier: dict, *, predictor=None) -> dict:
    """One task at one tier: strip, then gate, and keep the report tiny."""
    case = build_case(task, tier["tokens"], tier["tokens"] // 2)
    raw = predictor(case["prompt"]) if predictor is not None else case["raw"]
    stripped = strip_think_tags(raw)
    reason = gate_reason(task, stripped)
    return {
        "task": task,
        "fraction": tier["fraction"],
        "prompt_tokens": estimate_text(case["prompt"]),
        "think_tokens": tier["tokens"] // 2,
        "prompt_preview": case["prompt"][:PREVIEW_CHARS],
        "stripped_tokens": estimate_text(stripped),
        "answer_intact": stripped == stm.MOCK_ANSWERS[task],
        "gate_passed": reason is None,
        "gate_reason": reason,
    }


def run_stress(
    tasks: list[str],
    target_tokens: int,
    fractions: tuple[float, ...],
    *,
    mock: bool,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str | None = None,
    predictor_for=None,
) -> dict:
    """Every task at every tier, with pass/fail per tier."""
    if predictor_for is None:
        if mock:
            predictor_for = lambda task: stm.mock_predictor(task)
        else:
            predictor_for = lambda task: em.make_http_predictor(
                model or stm.QUANT_MODELS["Q4_K_M"], endpoint, num_ctx=target_tokens
            )
    tiers = tier_budgets(target_tokens, fractions)
    rows = [
        run_case(task, tier, predictor=predictor_for(task))
        for task in tasks
        for tier in tiers
    ]
    if not mock:
        # A live model's answer is never expected to equal the fixture.
        for row in rows:
            row["answer_intact"] = None
    by_tier = {}
    for tier in tiers:
        tier_rows = [row for row in rows if row["fraction"] == tier["fraction"]]
        by_tier[str(tier["fraction"])] = {
            "tokens": tier["tokens"],
            "cases": len(tier_rows),
            "passed": sum(1 for row in tier_rows if row["gate_passed"]),
            "failed": sum(1 for row in tier_rows if not row["gate_passed"]),
        }
    return {
        "schema_version": 1,
        "generated_by": "scripts/stress_context_budget.py",
        "mock": mock,
        "target_tokens": target_tokens,
        "tiers": tiers,
        "rows": rows,
        "summary": {
            "rows": len(rows),
            "passed": sum(1 for row in rows if row["gate_passed"]),
            "failed": sum(1 for row in rows if not row["gate_passed"]),
            "intact": sum(1 for row in rows if row["answer_intact"]),
            "by_tier": by_tier,
        },
        "ok": all(row["gate_passed"] for row in rows),
    }


def write_report(report: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / REPORT_NAME
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def parse_fractions(value: str) -> tuple[float, ...]:
    fractions = tuple(float(item) for item in value.split(",") if item.strip())
    if not fractions or any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError("tier fractions must be in (0, 1]")
    return fractions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress the context budget and re-check the gates as it fills."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument(
        "--tiers",
        default=",".join(str(fraction) for fraction in DEFAULT_TIER_FRACTIONS),
        help="context fractions to stress (default: 0.25,0.5,0.75,0.9,1.0)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", help="served model name override")
    parser.add_argument("--mock", action="store_true", help="offline fixed answers")
    parser.add_argument("--dry-run", action="store_true", help="plan only, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    if args.target_tokens < 1:
        parser.error("--target-tokens must be >= 1")
    try:
        fractions = parse_fractions(args.tiers)
    except ValueError as exc:
        parser.error(str(exc))

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        for tier in tier_budgets(args.target_tokens, fractions):
            print(
                f"tier {tier['fraction']:>4}: prompt={tier['tokens']} tokens, "
                f"think={tier['tokens'] // 2} tokens, tasks={','.join(tasks)}"
            )
        return 0

    report = run_stress(
        tasks,
        args.target_tokens,
        fractions,
        mock=args.mock,
        endpoint=args.endpoint,
        model=args.model,
    )
    for row in report["rows"]:
        marker = "PASS" if row["gate_passed"] else "FAIL"
        intact = "intact" if row["answer_intact"] else "changed"
        print(
            f"{marker}  {row['task']:<15} {row['fraction']:>4} "
            f"prompt~{row['prompt_tokens']:>4} answer={intact:<7} "
            f"{row['gate_reason'] or 'gate ok'}"
        )
    summary = report["summary"]
    print(
        f"context budget: {summary['passed']}/{summary['rows']} gates passed "
        f"at up to {args.target_tokens} tokens"
    )
    path = write_report(report, args.output_dir)
    print(f"report: {path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
