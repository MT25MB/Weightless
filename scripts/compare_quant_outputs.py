#!/usr/bin/env python3
"""Compare Q8_0 and Q4_K_M runs prompt by prompt.

Loads two run logs (JSON from eval_model/run_ollama_eval or JSONL), normalizes
think blocks, and reports per task: exact and normalized output agreement,
guardrail pass parity, and rows where think stripping changed the answer.

Usage:
    python scripts/compare_quant_outputs.py --q8-run a.json --q4-run b.json
    python scripts/compare_quant_outputs.py --mock
    python scripts/compare_quant_outputs.py --mock --dry-run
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

from scripts.filter_data import normalize_prompt
from scripts.generate_data import strip_think_tags

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASK_IDS = {
    "cli_helper_v1": "cli_helper",
    "json_formatter_v1": "json_formatter",
    "regex_builder_v1": "regex_builder",
}
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-compare")
MAX_DIVERGENCES = 5

MOCK_Q8 = [
    {"task": "cli_helper", "prompt": "list log files", "output": "find . -name '*.log'", "guardrail": "pass"},
    {"task": "json_formatter", "prompt": "event=login", "output": '{"event": "login"}', "guardrail": "missing_key:user"},
    {"task": "regex_builder", "prompt": "match words", "output": r"^[a-z]+$", "guardrail": "pass"},
]
MOCK_Q4 = [
    {"task": "cli_helper", "prompt": "list log files", "output": "find . -name '*.log'", "guardrail": "pass"},
    {"task": "json_formatter", "prompt": "event=login", "output": '{"event": "login"}', "guardrail": "missing_key:user"},
    {"task": "regex_builder", "prompt": "match words", "output": r"^[a-z]+", "guardrail": "test_case_failed:zz9-plural-q-0000"},
]


def task_name(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if value in TASKS:
        return value
    return TASK_IDS.get(value)


def read_rows(path: Path) -> list[dict]:
    """Flatten a JSON report or JSONL log into raw row dicts."""
    if path.suffix.casefold() == ".jsonl":
        return [
            row
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
            for row in [json.loads(line)]
            if isinstance(row, dict)
        ]
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    for key in ("per_example", "results"):
        rows = payload.get(key)
        if isinstance(rows, list):
            task = task_name(payload.get("task_id") or payload.get("task"))
            return [
                {**row, "task": row.get("task") or task}
                for row in rows
                if isinstance(row, dict)
            ]
    if "candidates" in payload:
        raise ValueError(f"{path}: candidate reports have no per-prompt rows")
    raise ValueError(f"{path}: no per_example or results rows")


def load_run(path: Path) -> dict[tuple[str, str], dict]:
    """Map (task, normalized prompt) -> verdict, think-normalized."""
    run: dict[tuple[str, str], dict] = {}
    for row in read_rows(path):
        raw = str(row.get("student", row.get("output", row.get("response", ""))))
        output = strip_think_tags(raw)
        prompt = normalize_prompt(str(row.get("prompt", "")))
        if not prompt:
            continue
        guardrail = row.get("guardrail")
        if guardrail is None:
            passed = row.get("student_verifier_pass")
            reason = row.get("student_verifier_reason")
            guardrail = "pass" if passed else (reason or "fail")
        run[(task_name(row.get("task")) or "unassigned", prompt)] = {
            "output": output,
            "normalized": normalize_prompt(output),
            "guardrail": guardrail,
            "think_stripped": raw != output,
        }
    return run


def _pct(value: float | None) -> str:
    """A rate, or "n/a" when nothing was compared."""
    return "n/a" if value is None else f"{value:.1%}"


def compare(q8: dict, q4: dict, tasks: list[str]) -> dict:
    """Agreement and divergence per task over shared prompts."""
    summary: dict = {}
    for task in tasks:
        keys = sorted(key for key in set(q8) & set(q4) if key[0] == task)
        exact = sum(1 for key in keys if q8[key]["output"] == q4[key]["output"])
        normalized = sum(
            1 for key in keys if q8[key]["normalized"] == q4[key]["normalized"]
        )
        guardrail_agree = sum(
            1
            for key in keys
            if (q8[key]["guardrail"] == "pass") == (q4[key]["guardrail"] == "pass")
        )
        divergences = [
            {
                "prompt": key[1],
                "q8": q8[key]["output"],
                "q4": q4[key]["output"],
                "q8_guardrail": q8[key]["guardrail"],
                "q4_guardrail": q4[key]["guardrail"],
            }
            for key in keys
            if q8[key]["normalized"] != q4[key]["normalized"]
            or (q8[key]["guardrail"] == "pass") != (q4[key]["guardrail"] == "pass")
        ][:MAX_DIVERGENCES]
        summary[task] = {
            "prompts": len(keys),
            "exact_match": exact,
            "exact_match_rate": round(exact / len(keys), 3) if keys else None,
            "normalized_match": normalized,
            "normalized_match_rate": round(normalized / len(keys), 3) if keys else None,
            "guardrail_agree": guardrail_agree,
            "guardrail_disagree": len(keys) - guardrail_agree,
            "think_stripping_changed": sum(
                1
                for key in keys
                if q8[key]["think_stripped"] != q4[key]["think_stripped"]
            ),
            "divergences": divergences,
        }
    return summary


def mock_runs() -> tuple[list[dict], list[dict]]:
    return list(MOCK_Q8), list(MOCK_Q4)


def load_mock(rows: list[dict]) -> dict:
    run = {}
    for row in rows:
        output = strip_think_tags(row["output"])
        run[(row["task"], normalize_prompt(row["prompt"]))] = {
            "output": output,
            "normalized": normalize_prompt(output),
            "guardrail": row["guardrail"],
            "think_stripped": row["output"] != output,
        }
    return run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Q8_0 and Q4_K_M outputs prompt by prompt."
    )
    parser.add_argument("--q8-run", type=Path)
    parser.add_argument("--q4-run", type=Path)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="use built-in fixtures")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")

    if args.mock and (args.q8_run is None or args.q4_run is None):
        q8_rows, q4_rows = mock_runs()
        q8, q4 = load_mock(q8_rows), load_mock(q4_rows)
        source = "mock fixtures"
    else:
        if args.q8_run is None or args.q4_run is None:
            parser.error("provide --q8-run and --q4-run (or --mock)")
        for path in (args.q8_run, args.q4_run):
            if not path.is_file():
                parser.error(f"run log not found: {path}")
        try:
            q8, q4 = load_run(args.q8_run), load_run(args.q4_run)
        except (OSError, TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        source = f"{args.q8_run} vs {args.q4_run}"

    if args.dry_run:
        print("[dry-run] no files written")
        print(f"source: {source} | tasks: {', '.join(tasks)}")
        print(f"shared prompts: {len(set(q8) & set(q4))}")
        return 0

    task_summary = compare(q8, q4, tasks)
    summary = {"source": source, "tasks": task_summary}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "quant-output-comparison.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for task, stats in task_summary.items():
        print(
            f"{task:<15} prompts={stats['prompts']:>3} exact={_pct(stats['exact_match_rate'])} "
            f"normalized={_pct(stats['normalized_match_rate'])} "
            f"guardrail_agree={stats['guardrail_agree']} disagree={stats['guardrail_disagree']} "
            f"think_changed={stats['think_stripping_changed']}"
        )
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
