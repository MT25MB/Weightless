#!/usr/bin/env python3
"""Batch evaluation against local Ollama models with deterministic gates.

Sends each held-out prompt to a served model, strips think blocks, scores the
answer with the task gatekeeper and writes JSON + JSONL reports. Mock mode is
fully offline; dry-run writes nothing.

Usage:
    python scripts/run_ollama_eval.py --task cli_helper --quant Q4_K_M --mock
    python scripts/run_ollama_eval.py --task json_formatter --quant Q8_0 `
        --limit 5 --out-dir D:/Weightless/v0.1.0/reports/ollama-eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts.filter_data import RowValidator, filter_rows
from scripts.generate_data import strip_think_tags
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_OUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ollama-eval")
QUANT_MODELS = {
    "Q8_0": "weightless-v6-q8",
    "Q4_K_M": "weightless-v6-q4",
}


def load_rows(task: str, split: Path | None, limit: int | None) -> list[dict]:
    """Validated rows from a split file (golden fixture by default)."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    path = split or (GOLDEN_DIR / f"{task}.jsonl")
    parsed = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    rows, _ = filter_rows(parsed, RowValidator(config, dedupe=False))
    return rows[:limit] if limit is not None else rows


def mock_predictor(rows: list[dict]):
    """Offline stand-in: echo each row's reference answer."""
    answers = {row["prompt"]: row["response"] for row in rows}
    return lambda prompt: answers.get(prompt, "")


def score_rows(task: str, rows: list[dict], predict) -> list[dict]:
    """Run each row, strip reasoning, and apply the task gatekeeper."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    results: list[dict] = []
    for row in rows:
        start = time.perf_counter()
        try:
            raw = predict(row["prompt"])
            error = None
        except Exception as exc:  # noqa: BLE001 - one bad call must not abort the batch
            raw, error = "", str(exc)
        latency_ms = (time.perf_counter() - start) * 1000
        output = strip_think_tags(raw)
        reason = (
            validator.validate({**row, "response": output}) if output else (error or "empty_output")
        )
        results.append(
            {
                "prompt": row["prompt"],
                "reference": row["response"],
                "raw_output": raw,
                "output": output,
                "guardrail": "pass" if reason is None else reason,
                "latency_ms": round(latency_ms, 3),
                "think_stripped": raw != output,
            }
        )
    return results


def summarize(results: list[dict]) -> dict:
    reasons = Counter(
        result["guardrail"] for result in results if result["guardrail"] != "pass"
    )
    passed = sum(1 for result in results if result["guardrail"] == "pass")
    latencies = [result["latency_ms"] for result in results]
    return {
        "rows": len(results),
        "passed": passed,
        "rejected": len(results) - passed,
        "pass_rate": passed / len(results) if results else 0.0,
        "reasons": dict(sorted(reasons.items())),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 3)
        if latencies
        else 0.0,
        "think_stripped": sum(1 for result in results if result["think_stripped"]),
    }


def write_reports(
    out_dir: Path, task: str, quant: str, model: str, mock: bool, results: list[dict]
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = em.timestamped_report_paths(out_dir, f"ollama-{task}-{quant.lower()}")[0]
    summary = {
        "generated_at": em.utc_timestamp(),
        "task": task,
        "quant": quant,
        "model": model,
        "mock": mock,
        "summary": summarize(results),
    }
    json_path = stamp
    jsonl_path = stamp.with_suffix(".jsonl")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    jsonl_path.write_text(
        "\n".join(json.dumps(result) for result in results) + ("\n" if results else ""),
        encoding="utf-8",
    )
    return json_path, jsonl_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate a served Ollama model with deterministic gates."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--quant", default="Q4_K_M", choices=sorted(QUANT_MODELS))
    parser.add_argument("--model", help="served model name (default: from --quant)")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--split", type=Path, help="held-out JSONL (default: golden)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true", help="offline deterministic run")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    model = args.model or QUANT_MODELS[args.quant]
    if args.split is not None and not args.split.is_file():
        parser.error(f"split not found: {args.split}")
    try:
        rows = load_rows(args.task, args.split, args.limit)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("[dry-run] no reports written")
        print(f"task={args.task} quant={args.quant} model={model} rows={len(rows)}")
        return 0
    predict = (
        mock_predictor(rows)
        if args.mock
        else em.make_http_predictor(model, args.endpoint, num_ctx=2048)
    )
    results = score_rows(args.task, rows, predict)
    json_path, jsonl_path = write_reports(
        args.out_dir, args.task, args.quant, model, args.mock, results
    )
    summary = summarize(results)
    print(
        f"{args.task}/{args.quant}: rows={summary['rows']} passed={summary['passed']} "
        f"rejected={summary['rejected']} think_stripped={summary['think_stripped']}"
    )
    if summary["reasons"]:
        print("reasons:", json.dumps(summary["reasons"]))
    print(f"reports: {json_path}, {jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
