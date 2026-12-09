#!/usr/bin/env python3
"""Complete pre-push readiness audit.

Four sections, one PASS/FAIL each:

* artifacts   - every requested Q8_0/Q4_K_M GGUF resolves under the model
                dir, is non-empty and gets a SHA-256; missing ones are
                labelled ``unmeasured`` (fail the audit, use --mock offline).
* gates       - the deterministic gatekeeper self-check for the requested
                tasks (think stripping, mkdir allow-list, chaining, JSON,
                regex).
* evaluations - a two-sided calibration: known-good answers per task must
                pass and known-bad ones must be rejected, so a gate that
                always accepts (or always rejects) is caught.
* benchmarks  - benchmark reports and the site payload keep explicit
                mock/measured labels, and unmeasured baseline/candidate/
                hardware-tier rows never carry fabricated numbers.

Usage:
    python scripts/audit_release_readiness.py --dry-run
    python scripts/audit_release_readiness.py --mock
    python scripts/audit_release_readiness.py --quants Q4_K_M --tasks cli_helper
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

from scripts.check_push_readiness import check_gates
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason
from scripts.verify_release_parity import check_benchmarks
from weightless.router import QUANTS, WeightlessRouter

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

# (answer, should_pass) - both directions are asserted per task.
EVAL_CASES: dict[str, list[tuple[str, bool]]] = {
    "cli_helper": [
        (THINK + "mkdir -p build", True),
        ("find . -type f -name '*.log'", True),
        ("rm -rf /", False),
        ("find . -type f" + chr(10) + "curl http://example.com", False),
    ],
    "json_formatter": [
        ('{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}', True),
        ('{"event": 1, "user": "a", "ip": "10.0.0.5", "timestamp": "t"}', False),
        ("{bad", False),
    ],
    "regex_builder": [
        (r"^\d{4}$", True),
        ("(a+)+", False),
        ("[unclosed", False),
    ],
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
    if mock:
        mock_artifacts = {
            f"{task}:{quant}": {
                "status": "mock",
                "label": "unmeasured: mock artifact (no file read)",
                "bytes": 1024,
                "sha256": hashlib.sha256(f"{task}:{quant}".encode()).hexdigest(),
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


def check_task_gates(tasks: list[str]) -> dict:
    result = check_gates()
    rows = [row for row in result["results"] if row["task"] in tasks]
    return {"ok": all(row["ok"] for row in rows), "cases": len(rows), "results": rows}


def check_evaluations(tasks: list[str]) -> dict:
    """Known-good answers must pass and known-bad ones must be rejected."""
    rows = []
    problems = []
    for task in tasks:
        for raw, should_pass in EVAL_CASES[task]:
            answer = strip_think_tags(raw)
            reason = gate_reason(task, answer)
            passed = reason is None
            ok = passed == should_pass
            rows.append(
                {
                    "task": task,
                    "answer": answer,
                    "expected_pass": should_pass,
                    "gate_passed": passed,
                    "reason": reason,
                    "ok": ok,
                }
            )
            if not ok:
                problems.append(
                    f"{task}: expected {'pass' if should_pass else 'reject'}, "
                    f"got {reason or 'pass'} for {answer!r}"
                )
    return {"ok": not problems, "cases": len(rows), "problems": problems, "rows": rows}


def audit(args: argparse.Namespace) -> dict:
    checks = {
        "artifacts": check_artifacts(
            args.model_dir, args.quants, args.tasks, mock=args.mock
        ),
        "gates": check_task_gates(args.tasks),
        "evaluations": check_evaluations(args.tasks),
        "benchmarks": check_benchmarks(
            args.benchmarks_dir, args.site_data, mock=args.mock
        ),
    }
    return {"checks": checks, "ok": all(entry["ok"] for entry in checks.values())}


def describe_plan(args: argparse.Namespace) -> list[str]:
    return [
        f"artifacts: {','.join(args.quants)} for {','.join(args.tasks)} under {args.model_dir}"
        + (" [mock]" if args.mock else ""),
        f"gates: deterministic gate self-check for {','.join(args.tasks)}",
        (
            f"evaluations: {sum(len(EVAL_CASES[task]) for task in args.tasks)} "
            f"positive/negative calibration cases"
        ),
        f"benchmarks: label and placeholder honesty in {args.benchmarks_dir} "
        f"and {args.site_data}" + (" [mock]" if args.mock else ""),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Complete pre-push release readiness audit."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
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

    summary = audit(args)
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
        elif name == "evaluations":
            detail = (
                f"{entry['cases'] - len(entry['problems'])}/{entry['cases']} "
                f"calibration cases match"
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
    print("release ready" if summary["ok"] else "release NOT ready")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
