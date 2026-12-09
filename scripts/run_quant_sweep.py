#!/usr/bin/env python3
"""Run a coordinated Q8_0/Q4_K_M sweep and record benchmark rows.

For every task/quant pair the sweep resolves the local artifact, runs one
fixed prompt through the model, strips think blocks and applies the same
deterministic gatekeepers as the pipeline (safe CLI, strict JSON, valid
regex). Rows are written to artifacts/benchmarks/quant-sweep/ as structured
records:

* measured rows carry real latency_ms and tokens_per_second plus the artifact
  path - only when a live model actually ran.
* unmeasured rows carry no numbers at all, only an explicit label explaining
  why (missing artifact, or a mock sweep that checked gates offline).

Exit code is 1 when any gated answer fails; a sweep with only unmeasured rows
still exits 0 because nothing was disproved.

Usage:
    python scripts/run_quant_sweep.py --dry-run
    python scripts/run_quant_sweep.py --mock
    python scripts/run_quant_sweep.py --quants Q4_K_M --tasks cli_helper
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts import smoke_test_models as stm
from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from weightless.perf import current_peak_rss_bytes
from weightless.router import QUANTS, WeightlessRouter
from weightless.task_schema import load_task_config

TASKS = stm.TASKS
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_ENDPOINT = "http://localhost:11434"
SWEEP_SUBDIR = "quant-sweep"
MOCK_LABEL = "unmeasured: mock sweep (gate results only, no performance numbers)"


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def timed(predict, prompt: str) -> tuple[str, float]:
    start = time.perf_counter()
    raw = predict(prompt)
    return raw, (time.perf_counter() - start) * 1000


def gate(config, output: str) -> dict:
    reason = RowValidator(config, dedupe=False).validate(
        {
            "task_id": config.task_id,
            "teacher_model": "quant-sweep",
            "prompt": "sweep",
            "response": output,
        }
    )
    return {"passed": reason is None, "reason": reason}


def sweep_plan(
    quants: list[str], tasks: list[str], model_dir: Path, *, mock: bool
) -> list[dict]:
    """What each pair would do, without running or writing anything."""
    router = None if mock else WeightlessRouter(home=model_dir)
    plan = []
    for quant in quants:
        for task in tasks:
            entry = {"quant": quant, "task": task}
            if router is None:
                plan.append({**entry, "mode": "mock gate only"})
                continue
            try:
                entry["artifact"] = str(router.model_path(task, quant))
                entry["mode"] = "measured"
            except (FileNotFoundError, ValueError) as exc:
                entry["mode"] = "unmeasured"
                entry["label"] = f"unmeasured: {exc}"
            plan.append(entry)
    return plan


def run_sweep(
    quants: list[str],
    tasks: list[str],
    *,
    mock: bool,
    model_dir: Path,
    endpoint: str,
    model: str | None = None,
) -> dict:
    """Gate one fixed prompt per pair and record only real measurements."""
    router = None if mock else WeightlessRouter(home=model_dir)
    rows: list[dict] = []
    for quant in quants:
        for task in tasks:
            config = load_task_config(TASKS_DIR / f"{task}.yaml")
            base = {"task": task, "quant": quant, "prompt": stm.PROMPTS[task]}
            if router is not None:
                try:
                    artifact = router.model_path(task, quant)
                except (FileNotFoundError, ValueError) as exc:
                    rows.append(
                        {
                            **base,
                            "measured": False,
                            "status": "unmeasured",
                            "label": f"unmeasured: {exc}",
                            "latency_ms": None,
                            "tokens_per_second": None,
                            "gate": None,
                        }
                    )
                    continue
            predict = (
                stm.mock_predictor(task)
                if mock
                else em.make_http_predictor(
                    model or stm.QUANT_MODELS[quant], endpoint, num_ctx=2048
                )
            )
            try:
                raw, latency_ms = timed(predict, stm.PROMPTS[task])
            except Exception as exc:  # noqa: BLE001 - one broken pair must not abort
                rows.append(
                    {
                        **base,
                        "measured": False,
                        "status": "unmeasured",
                        "label": f"unmeasured: predict failed ({exc})",
                        "latency_ms": None,
                        "tokens_per_second": None,
                        "gate": None,
                    }
                )
                continue
            output = strip_think_tags(raw)
            verdict = gate(config, output)
            if mock:
                rows.append(
                    {
                        **base,
                        "measured": False,
                        "status": "mock",
                        "label": MOCK_LABEL,
                        "latency_ms": None,
                        "tokens_per_second": None,
                        "gate": verdict,
                    }
                )
                continue
            seconds = latency_ms / 1000
            rows.append(
                {
                    **base,
                    "measured": True,
                    "status": "measured",
                    "artifact": str(artifact),
                    "latency_ms": round(latency_ms, 2),
                    "tokens_per_second": (
                        round(len(output.split()) / seconds, 1) if seconds else 0.0
                    ),
                    "gate": verdict,
                }
            )
    gated = [row for row in rows if row["gate"] is not None]
    failed = [row for row in gated if not row["gate"]["passed"]]
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_quant_sweep.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "rows": rows,
        "summary": {
            "rows": len(rows),
            "measured": sum(1 for row in rows if row["measured"]),
            "unmeasured": sum(1 for row in rows if not row["measured"]),
            "gated": len(gated),
            "gate_passed": len(gated) - len(failed),
            "gate_failed": len(failed),
        },
        "peak_rss_bytes": current_peak_rss_bytes() if not mock else None,
        "ok": not failed,
    }


def write_sweep(report: dict, benchmarks_dir: Path, stamp: str | None = None) -> Path:
    directory = benchmarks_dir / SWEEP_SUBDIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"sweep-{stamp or utc_stamp()}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep Q8_0/Q4_K_M artifacts with gates and record benchmark rows."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", help="served model name override")
    parser.add_argument("--mock", action="store_true", help="offline gate-only sweep")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    quants = [item.strip() for item in args.quants.split(",") if item.strip()]
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in quants if item not in QUANTS] + [
        item for item in tasks if item not in TASKS
    ]
    if unknown:
        parser.error(f"unknown quant or task: {unknown}")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        for entry in sweep_plan(quants, tasks, args.model_dir, mock=args.mock):
            target = entry.get("artifact") or entry.get("label") or entry["mode"]
            print(f"sweep: {entry['quant']}/{entry['task']} -> {target}")
        return 0

    report = run_sweep(
        quants,
        tasks,
        mock=args.mock,
        model_dir=args.model_dir,
        endpoint=args.endpoint,
        model=args.model,
    )
    path = write_sweep(report, args.benchmarks_dir)
    for row in report["rows"]:
        verdict = "no gate" if row["gate"] is None else (
            "pass" if row["gate"]["passed"] else f"FAIL {row['gate']['reason']}"
        )
        numbers = (
            f"{row['latency_ms']} ms, {row['tokens_per_second']} tok/s"
            if row["measured"]
            else row["label"]
        )
        print(f"{row['quant']:<7} {row['task']:<15} {verdict:<10} {numbers}")
    summary = report["summary"]
    print(
        f"sweep: {summary['rows']} rows, {summary['measured']} measured, "
        f"{summary['unmeasured']} unmeasured, {summary['gate_passed']}/{summary['gated']} gated pass"
    )
    print(f"report: {path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
