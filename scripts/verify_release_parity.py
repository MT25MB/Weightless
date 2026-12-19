#!/usr/bin/env python3
"""End-to-end release parity and honesty gate.

Verifies four things and reports one PASS/FAIL per section:

* artifacts    - every requested Q8_0/Q4_K_M GGUF resolves under the model
                 dir, is non-empty and gets a SHA-256; missing ones are
                 labelled ``unmeasured`` (and fail the parity gate, use
                 --mock offline).
* gates        - the deterministic gatekeepers still behave after think
                 stripping (mkdir allow-list, chaining, strict JSON, regex).
* task_outputs - the explorer examples in docs/data/task_examples.js declare
                 themselves samples and every claimed ``expected``/``distilled``
                 answer passes its task gate; ``baseline`` answers are only
                 informational because they are intentionally weaker.
* benchmarks   - benchmark reports and the site payload keep explicit
                 mock/measured labels, and unmeasured rows never carry numbers.

Usage:
    python scripts/verify_release_parity.py --dry-run
    python scripts/verify_release_parity.py --mock
    python scripts/verify_release_parity.py --quants Q4_K_M --tasks cli_helper
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import smoke_test_models as stm
from scripts.check_push_readiness import check_gates as runtime_gate_check
from scripts.check_push_readiness import placeholder_problems
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason
from weightless.router import QUANTS, WeightlessRouter

TASKS = stm.TASKS
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_TASK_EXAMPLES = REPO_ROOT / "docs" / "data" / "task_examples.js"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
CLAIMED_FIELDS = ("expected", "distilled")
BASELINE_FIELD = "baseline"
MEASUREMENT_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
)
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

MOCK_TASK_EXAMPLES: dict = {
    "status": "sample",
    "note": "Mock fixtures: not measurements.",
    "tasks": {
        "cli_helper": {
            "cases": [
                {
                    "prompt": stm.PROMPTS["cli_helper"],
                    "expected": THINK + "mkdir -p build",
                    "distilled": THINK + "mkdir -p build",
                    "baseline": "sudo find .",
                }
            ]
        },
        "json_formatter": {
            "cases": [
                {
                    "prompt": stm.PROMPTS["json_formatter"],
                    "expected": THINK + stm.MOCK_ANSWERS["json_formatter"],
                    "distilled": stm.MOCK_ANSWERS["json_formatter"],
                    "baseline": "not json",
                }
            ]
        },
        "regex_builder": {
            "cases": [
                {
                    "prompt": stm.PROMPTS["regex_builder"],
                    "expected": THINK + r"^\d{4}$",
                    "distilled": r"^\d{4}$",
                    "baseline": "[unclosed",
                }
            ]
        },
        "sql_query": {
            "cases": [
                {
                    "prompt": stm.PROMPTS["sql_query"],
                    "expected": THINK + stm.MOCK_ANSWERS["sql_query"],
                    "distilled": stm.MOCK_ANSWERS["sql_query"],
                    "baseline": "delete from users",
                }
            ]
        },
        "shell_pipeline": {
            "cases": [
                {
                    "prompt": stm.PROMPTS["shell_pipeline"],
                    "expected": THINK + stm.MOCK_ANSWERS["shell_pipeline"],
                    "distilled": stm.MOCK_ANSWERS["shell_pipeline"],
                    "baseline": "find ./var | sudo tee x",
                }
            ]
        },
    },
}
MOCK_BENCH_REPORT: dict = {
    "mock": True,
    "model_path": "mock://student-q8_0.gguf",
    "tiers": [
        {
            "tier": "tier0_local_rig",
            "p95_latency_ms": 1.0,
            "tokens_per_second": 1.0,
            "peak_rss_bytes": 1024,
        }
    ],
}
MOCK_SITE_DATA: dict = {
    "status": "sample",
    "tiers": [
        {
            "tier": "tier0_local_rig",
            "measured": True,
            "p95_latency_ms": 1.0,
            "tokens_per_second": 1.0,
            "peak_rss_bytes": 1024,
        },
        {
            "tier": "tier1_constrained_cpu",
            "measured": False,
            "p95_latency_ms": None,
            "tokens_per_second": None,
            "peak_rss_bytes": None,
        },
    ],
    "candidates": [{"name": "base-model", "measured": False, "p95_latency_ms": None}],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_artifacts(
    model_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    """Requested artifacts must exist and be hashed; mock rows are labelled."""
    if mock:
        mock_artifacts = {
            f"{task}:{quant}": {
                "status": "mock",
                "label": "unmeasured: mock artifact (no file read)",
            }
            for task in tasks
            for quant in quants
        }
        return {"ok": True, "mock": True, "artifacts": mock_artifacts, "problems": []}
    router = WeightlessRouter(home=model_dir)
    artifacts: dict[str, dict] = {}
    problems: list[str] = []
    hashes: dict[Path, str] = {}
    for task in tasks:
        for quant in quants:
            key = f"{task}:{quant}"
            try:
                path = router.model_path(task, quant)
            except (FileNotFoundError, ValueError) as exc:
                artifacts[key] = {"status": "missing", "label": f"unmeasured: {exc}"}
                problems.append(key)
                continue
            size = path.stat().st_size
            if not size:
                artifacts[key] = {
                    "status": "missing",
                    "label": f"unmeasured: empty artifact {path}",
                }
                problems.append(key)
                continue
            artifacts[key] = {
                "status": "verified",
                "path": str(path),
                "bytes": size,
                "sha256": hashes.setdefault(path, sha256_file(path)),
            }
    return {"ok": not problems, "mock": False, "artifacts": artifacts, "problems": problems}


def check_gates(tasks: list[str]) -> dict:
    """The deterministic gatekeeper self-check, filtered to the requested tasks."""
    result = runtime_gate_check()
    rows = [row for row in result["results"] if row["task"] in tasks]
    return {"ok": all(row["ok"] for row in rows), "cases": len(rows), "results": rows}


def load_task_examples(path: Path) -> dict:
    """Parse the explorer payload out of its JS wrapper."""
    text = path.read_text(encoding="utf-8-sig")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError(f"{path}: no JSON object found")
    payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return payload


def check_task_outputs(examples: dict, tasks: list[str]) -> dict:
    """Claimed good answers must pass; weak baselines stay informational."""
    problems: list[str] = []
    rows: list[dict] = []
    if examples.get("status") != "sample":
        problems.append(
            f"examples must declare status 'sample', got {examples.get('status')!r}"
        )
    entries = examples.get("tasks") or {}
    for task in tasks:
        entry = entries.get(task)
        if not isinstance(entry, dict):
            rows.append(
                {"task": task, "status": "unmeasured", "label": "unmeasured: no explorer examples"}
            )
            continue
        for index, case in enumerate(entry.get("cases") or [], start=1):
            for field in CLAIMED_FIELDS:
                raw = case.get(field)
                if not isinstance(raw, str):
                    continue
                reason = gate_reason(task, strip_think_tags(raw))
                rows.append(
                    {
                        "task": task,
                        "case": index,
                        "field": field,
                        "gate_passed": reason is None,
                        "reason": reason,
                    }
                )
                if reason is not None:
                    problems.append(f"{task} case {index} {field}: {reason}")
            baseline = case.get(BASELINE_FIELD)
            if isinstance(baseline, str):
                reason = gate_reason(task, strip_think_tags(baseline))
                rows.append(
                    {
                        "task": task,
                        "case": index,
                        "field": BASELINE_FIELD,
                        "informational": True,
                        "gate_passed": reason is None,
                        "reason": reason,
                    }
                )
    return {"ok": not problems, "problems": problems, "rows": rows}


def site_row_problems(name: str, payload: dict) -> list[str]:
    """Site rows must be flagged measured, and unmeasured rows stay empty."""
    problems = []
    for row in (payload.get("tiers") or []) + (payload.get("candidates") or []):
        label = row.get("tier") or row.get("name") or "unnamed"
        if "measured" not in row:
            problems.append(f"{name}: {label} has no explicit measured flag")
            continue
        if row["measured"]:
            continue
        for field in MEASUREMENT_FIELDS:
            if row.get(field) is not None:
                problems.append(f"{name}: {label} unmeasured but has {field}")
    return problems


def check_benchmarks(benchmarks_dir: Path, site_data: Path, *, mock: bool) -> dict:
    """Explicit mock/measured labels, and no numbers on unmeasured rows."""
    problems: list[str] = []
    warnings: list[str] = []
    reports = 0
    if mock:
        payloads = [("mock-report.json", MOCK_BENCH_REPORT), ("mock-site.json", MOCK_SITE_DATA)]
    else:
        payloads = []
        if benchmarks_dir.is_dir():
            for path in sorted(benchmarks_dir.rglob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if isinstance(payload, dict) and "tiers" in payload:
                    payloads.append((path.name, payload))
        if site_data.is_file():
            payloads.append((site_data.name, json.loads(site_data.read_text(encoding="utf-8-sig"))))
    for name, payload in payloads:
        if "candidates" in payload:
            problems.extend(site_row_problems(name, payload))
            continue
        reports += 1
        if not isinstance(payload.get("mock"), bool):
            warnings.append(f"{name}: missing explicit mock/measured label")
        problems.extend(f"{name}: {item}" for item in placeholder_problems(payload))
    return {
        "ok": not problems,
        "mock": mock,
        "reports": reports,
        "problems": problems,
        "warnings": warnings,
    }


def verify(args: argparse.Namespace) -> dict:
    examples = (
        MOCK_TASK_EXAMPLES if args.mock else load_task_examples(args.task_examples)
    )
    checks = {
        "artifacts": check_artifacts(args.model_dir, args.quants, args.tasks, mock=args.mock),
        "gates": check_gates(args.tasks),
        "task_outputs": check_task_outputs(examples, args.tasks),
        "benchmarks": check_benchmarks(args.benchmarks_dir, args.site_data, mock=args.mock),
    }
    return {"checks": checks, "ok": all(entry["ok"] for entry in checks.values())}


def describe_plan(args: argparse.Namespace) -> list[str]:
    return [
        f"artifacts: {','.join(args.quants)} for {','.join(args.tasks)} under {args.model_dir}"
        + (" [mock]" if args.mock else ""),
        f"gates: deterministic gate self-check for {','.join(args.tasks)}",
        f"task_outputs: claimed answers in {args.task_examples}"
        + (" [mock fixtures]" if args.mock else ""),
        f"benchmarks: labels and placeholders in {args.benchmarks_dir} and {args.site_data}"
        + (" [mock fixtures]" if args.mock else ""),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify release parity and benchmark honesty end to end."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--task-examples", type=Path, default=DEFAULT_TASK_EXAMPLES)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--out-json", type=Path, help="optional JSON report path")
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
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
    args.quants = quants
    args.tasks = tasks

    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        for line in describe_plan(args):
            print(line)
        return 0

    summary = verify(args)
    for name, entry in summary["checks"].items():
        marker = "PASS" if entry["ok"] else "FAIL"
        if name == "artifacts":
            verified = sum(
                1 for item in entry["artifacts"].values() if item["status"] == "verified"
            )
            detail = (
                f"{verified}/{len(entry['artifacts'])} verified"
                + (" [mock]" if entry["mock"] else "")
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        elif name == "gates":
            passed = sum(1 for row in entry["results"] if row["ok"])
            detail = f"{passed}/{entry['cases']} cases behave"
        elif name == "task_outputs":
            claimed = [
                row
                for row in entry["rows"]
                if "gate_passed" in row and not row.get("informational")
            ]
            detail = (
                f"{sum(1 for row in claimed if row['gate_passed'])}/{len(claimed)} claimed "
                f"answers pass"
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        else:
            detail = (
                f"{entry['reports']} report(s), {len(entry['warnings'])} warning(s)"
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        print(f"{marker}  {name:<12} {detail}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"report: {args.out_json}")
    print("release parity verified" if summary["ok"] else "release parity FAILED")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
