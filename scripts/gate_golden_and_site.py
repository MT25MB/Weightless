#!/usr/bin/env python3
"""Golden evaluation plus site and quality readiness gate.

Sections:

* golden     - every reference in tests/fixtures/golden/<task>.jsonl must pass
               its task verifier (single line, length, no fences/backticks,
               allow-listed CLI first token and blocked substrings, JSON keys
               and closed schema, regex compile and match/reject assertions).
               A --candidate-run (JSONL) is scored the same way; a candidate
               that fails where its reference passed is a regression, and
               --fail-on-regression turns that into exit 1.
* readiness  - `scripts/sync_site.py --check` and `scripts/check_quality.py
               --skip-tests` must exit 0 (the test half of quality is the
               golden evaluation itself; running pytest here would recurse).
* placeholders - reports and the site payload (docs/data/benchmarks.js) keep
               explicit mock/measured labels, and unmeasured rows never carry
               numbers.

The report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/gate_golden_and_site.py --dry-run
    python scripts/gate_golden_and_site.py --mock
    python scripts/gate_golden_and_site.py --candidate-run run.jsonl --fail-on-regression
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.check_push_readiness import placeholder_problems
from scripts.filter_data import RowValidator, normalize_prompt
from scripts.generate_data import strip_think_tags
from scripts.verify_release_parity import site_row_problems
from weightless.guardrails import TASKS
from weightless.task_schema import load_task_config

TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\golden-site")
REPORT_NAME = "golden-site-gate.json"
PREVIEW_CHARS = 100

MOCK_SITE: dict = {
    "tiers": [
        {"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024},
        {"tier": "tier1_constrained_cpu", "measured": False, "status": "pending", "p95_latency_ms": None, "tokens_per_second": None, "peak_rss_bytes": None},
    ],
    "candidates": [],
}
MOCK_REPORT: dict = {
    "mock": True,
    "model_path": "mock://student-q8_0.gguf",
    "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": 1.0}],
}


def preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc!s}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def load_js_payload(path: Path) -> dict | None:
    """The JSON object embedded in a generated JS file."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8-sig")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def candidate_index(path: Path | None, tasks: list[str]) -> dict[tuple[str, str], str]:
    """(task, normalized prompt) -> candidate answer."""
    if path is None:
        return {}
    by_id = {
        load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in tasks
    }
    index: dict = {}
    for row in load_jsonl(path):
        task = by_id.get(str(row.get("task_id")))
        if task is None:
            continue
        key = (task, normalize_prompt(str(row.get("prompt", ""))))
        index.setdefault(key, str(row.get("response", "")))
    return index


def evaluate_golden(
    tasks: list[str], golden_dir: Path, candidates: dict[tuple[str, str], str]
) -> dict:
    per_task = {}
    fixture_errors: list[dict] = []
    regressions: list[dict] = []
    for task in tasks:
        path = golden_dir / f"{task}.jsonl"
        if not path.is_file():
            per_task[task] = {"rows": 0, "label": f"unmeasured: no golden rows at {path}"}
            fixture_errors.append({"task": task, "prompt": None, "reason": "golden file missing"})
            continue
        config = load_task_config(TASKS_DIR / f"{task}.yaml")
        validator = RowValidator(config, dedupe=False)
        rows = load_jsonl(path)
        cases = []
        for row in rows:
            prompt = str(row.get("prompt", ""))
            reference = strip_think_tags(str(row.get("response", "")))
            reference_reason = validator.validate({**row, "response": reference})
            if reference_reason is not None:
                fixture_errors.append({"task": task, "prompt": preview(prompt), "reason": reference_reason})
            candidate_raw = candidates.get((task, normalize_prompt(prompt)))
            candidate = (
                strip_think_tags(candidate_raw) if candidate_raw is not None else reference
            )
            candidate_reason = validator.validate({**row, "response": candidate})
            regression = reference_reason is None and candidate_reason is not None
            if regression:
                regressions.append(
                    {"task": task, "prompt": preview(prompt), "reason": candidate_reason}
                )
            cases.append(
                {
                    "prompt": preview(prompt),
                    "source": "candidate" if candidate_raw is not None else "reference",
                    "reference_reason": reference_reason,
                    "candidate_reason": candidate_reason,
                    "regression": regression,
                }
            )
        per_task[task] = {
            "rows": len(cases),
            "passed": sum(1 for case in cases if case["candidate_reason"] is None),
            "regressions": sum(1 for case in cases if case["regression"]),
            "cases": cases,
        }
    return {
        "per_task": per_task,
        "fixture_errors": fixture_errors,
        "regressions": regressions,
        "regression_count": len(regressions),
        "ok": not fixture_errors,
    }


def readiness(repo_root: Path, runner=subprocess.run, *, mock: bool = False) -> dict:
    """sync_site --check and check_quality --skip-tests must exit 0."""
    commands = {
        "sync_site": [sys.executable, str(repo_root / "scripts" / "sync_site.py"), "--check"],
        "check_quality": [sys.executable, str(repo_root / "scripts" / "check_quality.py"), "--skip-tests"],
    }
    rows = []
    problems: list[str] = []
    for name, command in commands.items():
        if mock:
            rows.append(
                {
                    "check": name,
                    "command": command,
                    "returncode": None,
                    "label": f"unmeasured: {name} not run in mock mode",
                    "ok": True,
                }
            )
            continue
        try:
            completed = runner(command, cwd=repo_root, check=False, capture_output=True, text=True)
        except (OSError, subprocess.SubprocessError) as exc:
            rows.append({"check": name, "command": command, "returncode": None, "label": f"unmeasured: {name} could not run ({exc})", "ok": False})
            problems.append(f"{name}: {exc}")
            continue
        ok = completed.returncode == 0
        rows.append(
            {
                "check": name,
                "command": command,
                "returncode": completed.returncode,
                "label": None if ok else f"unmeasured: {name} failed with exit {completed.returncode}",
                "ok": ok,
            }
        )
        if not ok:
            problems.append(f"{name}: exit {completed.returncode}")
    return {"rows": rows, "problems": problems, "ok": not problems}


def placeholder_section(benchmarks_dir: Path, site_data: Path, *, mock: bool) -> dict:
    if mock:
        payloads = [("mock-site.js", MOCK_SITE), ("mock-report.json", MOCK_REPORT)]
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
        site_payload = load_js_payload(site_data)
        if site_payload is not None:
            payloads.append((site_data.name, site_payload))
    problems: list[str] = []
    warnings = []
    for name, payload in payloads:
        if "candidates" in payload:
            problems.extend(f"{name}: {problem}" for problem in site_row_problems(name, payload))
            continue
        if not isinstance(payload.get("mock"), bool):
            warnings.append(f"{name}: missing explicit mock/measured label")
        problems.extend(f"{name}: {problem}" for problem in placeholder_problems(payload))
    return {
        "payloads": len(payloads),
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }


def build_gate(args: argparse.Namespace, runner=subprocess.run) -> dict:
    try:
        candidates = candidate_index(args.candidate_run, args.tasks)
        golden = evaluate_golden(args.tasks, args.golden_dir, candidates)
    except (OSError, TypeError, ValueError) as exc:
        golden = {"per_task": {}, "fixture_errors": [{"reason": str(exc)}], "regressions": [], "regression_count": 0, "ok": False}
    ready = readiness(REPO_ROOT, runner, mock=args.mock)
    placeholders = placeholder_section(args.benchmarks_dir, args.site_data, mock=args.mock)
    regression_ok = not (args.fail_on_regression and golden["regression_count"])
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_golden_and_site.py",
        "mock": args.mock,
        "fail_on_regression": args.fail_on_regression,
        "golden": golden,
        "readiness": ready,
        "placeholders": placeholders,
        "summary": {
            "golden_rows": sum(entry.get("rows", 0) for entry in golden["per_task"].values()),
            "fixture_errors": len(golden["fixture_errors"]),
            "regressions": golden["regression_count"],
            "readiness_checks": len(ready["rows"]),
            "placeholder_problems": len(placeholders["problems"]),
        },
        "ok": golden["ok"] and ready["ok"] and placeholders["ok"] and regression_ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Golden evaluation plus site and quality readiness gate."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-run", type=Path, help="optional JSONL of candidate answers")
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in args.tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    if args.candidate_run is not None and not args.candidate_run.is_file():
        parser.error(f"candidate run not found: {args.candidate_run}")

    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        print(f"golden: {args.golden_dir} for {','.join(args.tasks)}")
        print(f"readiness: sync_site --check and check_quality --skip-tests under {REPO_ROOT}")
        print(f"placeholders: {args.benchmarks_dir} and {args.site_data}")
        return 0

    gate = build_gate(args)
    golden = gate["golden"]
    for task, entry in golden["per_task"].items():
        if entry.get("label"):
            print(f"{task:<15} {entry['label']}")
        else:
            print(
                f"{task:<15} rows={entry['rows']:>2} passed={entry['passed']:>2} "
                f"regressions={entry['regressions']}"
            )
    for error in golden["fixture_errors"]:
        print(f"FIXTURE {error.get('task')}/{error.get('prompt')}: {error.get('reason')}")
    for regression in golden["regressions"]:
        print(f"REGRESSION {regression['task']}/{regression['prompt']}: {regression['reason']}")
    for row in gate["readiness"]["rows"]:
        print(
            f"readiness {row['check']:<13} exit={row['returncode']} "
            f"{row['label'] or 'ok'}"
        )
    placeholders = gate["placeholders"]
    print(
        f"placeholders {placeholders['payloads']} payload(s), "
        f"{len(placeholders['warnings'])} warning(s), "
        f"{len(placeholders['problems'])} problem(s)"
    )
    summary = gate["summary"]
    print(
        f"golden and site: {summary['golden_rows']} golden row(s), "
        f"{summary['fixture_errors']} fixture error(s), {summary['regressions']} regression(s), "
        f"{summary['placeholder_problems']} placeholder problem(s)"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    print("golden and site gate passed" if gate["ok"] else "golden and site gate FAILED")
    return 0 if gate["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
