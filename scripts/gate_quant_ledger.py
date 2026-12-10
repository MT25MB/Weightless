#!/usr/bin/env python3
"""Gate the quant ledger with a JSON-path deep diff against the stored one.

Builds the ledger (artifacts, per-task gates, measured benchmarks, unmeasured
labels) and compares it field by field with the previous snapshot:

* added / removed / changed / type_changed / length_changed entries, each with
  its exact JSON path (``$.artifacts.cli_helper:Q8_0.status``);
* evidence loss is a failure: a verified artifact that disappeared or changed,
  a gate flipping from passing to failing, or measured benchmark entries that
  shrank;
* everything else (new rows, improvements, label changes) is informational.

Usage:
    python scripts/gate_quant_ledger.py --dry-run
    python scripts/gate_quant_ledger.py --mock
    python scripts/gate_quant_ledger.py --quants Q4_K_M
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

from scripts.publish_bench_ledger import collect_benchmarks
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-ledger-gate")
LEDGER_NAME = "quant-ledger-gate.json"
MAX_EXAMPLES = 8
PREVIEW_CHARS = 120


def preview(value: object) -> object:
    """Shorten long values so a diff entry stays small."""
    if isinstance(value, str) and len(value) > PREVIEW_CHARS:
        return value[:PREVIEW_CHARS] + "..."
    if isinstance(value, (dict, list)):
        text = json.dumps(value)
        return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."
    return value


def deep_diff(before: object, after: object, path: str = "$") -> list[dict]:
    """Every difference with its JSON path and kind."""
    diffs: list[dict] = []
    if type(before) is not type(after):
        return [
            {
                "path": path,
                "kind": "type_changed",
                "before": type(before).__name__,
                "after": type(after).__name__,
            }
        ]
    if isinstance(before, dict):
        assert isinstance(after, dict)
        for key in sorted(set(before) | set(after), key=str):
            child = f"{path}.{key}"
            if key not in before:
                diffs.append({"path": child, "kind": "added", "after": preview(after[key])})
            elif key not in after:
                diffs.append({"path": child, "kind": "removed", "before": preview(before[key])})
            else:
                diffs.extend(deep_diff(before[key], after[key], child))
    elif isinstance(before, list):
        assert isinstance(after, list)
        if len(before) != len(after):
            diffs.append(
                {"path": path, "kind": "length_changed", "before": len(before), "after": len(after)}
            )
        for index, (left, right) in enumerate(zip(before, after)):
            diffs.extend(deep_diff(left, right, f"{path}[{index}]"))
    elif before != after:
        diffs.append(
            {"path": path, "kind": "changed", "before": preview(before), "after": preview(after)}
        )
    return diffs


def classify_diffs(diffs: list[dict]) -> dict:
    """Evidence loss is a problem; anything else is informational."""
    problems: list[str] = []
    informational: list[str] = []
    for diff in diffs:
        path, kind = diff["path"], diff["kind"]
        if path.startswith("$.gates.") and kind == "changed" and diff.get("before") is True and diff.get("after") is False:
            problems.append(f"{path}: gate flipped to failing")
        elif path.startswith("$.artifacts.") and kind in {"removed", "changed", "type_changed"}:
            before = diff.get("before")
            was_verified = before == "verified" or (
                isinstance(before, str) and before.startswith("verified")
            ) or (isinstance(before, dict) and before.get("status") == "verified") or (
                isinstance(before, str) and '"status": "verified"' in before
            )
            if was_verified:
                problems.append(f"{path}: artifact evidence {kind}")
            else:
                informational.append(f"{path}: {kind}")
        elif path.startswith("$.benchmarks.measured") and kind in {"removed", "length_changed", "changed"}:
            problems.append(f"{path}: measured benchmark evidence {kind}")
        else:
            informational.append(f"{path}: {kind}")
    return {"problems": problems, "informational": informational, "ok": not problems}


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(
        {"row": "benchmarks", "label": f"unmeasured: mock-only report {name}"}
        for name in benchmarks["mock_reports"]
    )
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not benchmarks["placeholder_problems"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_quant_ledger.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "ok": ok,
    }


def read_ledger(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gate the quant ledger with a JSON-path deep diff."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ledger", type=Path, help="stored ledger (default: output dir)")
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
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

    ledger = build_ledger(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    ledger_path = args.ledger or (None if args.mock else args.output_dir / LEDGER_NAME)
    stored = read_ledger(ledger_path) if ledger_path else None
    diffs = deep_diff(stored, ledger) if stored else []
    classified: dict = (
        classify_diffs(diffs) if stored else {"problems": [], "informational": [], "ok": True}
    )
    artifacts = ledger["artifacts"]
    verified = sum(1 for entry in artifacts.values() if entry["status"] == "verified")
    print(
        f"artifacts {verified}/{len(artifacts)} verified | "
        f"gates {sum(1 for entry in ledger['gates'].values() if entry['ok'])}/{len(ledger['gates'])} ok | "
        f"benchmarks {len(ledger['benchmarks']['measured'])} measured | "
        f"labels {len(ledger['unmeasured'])}"
    )
    if not stored:
        print("deep diff: no stored ledger to compare")
    else:
        kinds: dict[str, int] = {}
        for diff in diffs:
            kinds[diff["kind"]] = kinds.get(diff["kind"], 0) + 1
        print(f"deep diff: {len(diffs)} difference(s) {kinds}")
        for problem in classified["problems"][:MAX_EXAMPLES]:
            print(f"EVIDENCE-LOSS {problem}")
        for note in classified["informational"][:MAX_EXAMPLES]:
            print(f"info {note}")
    ok = ledger["ok"] and classified["ok"]
    print("quant ledger gated" if ok else "quant ledger gate FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0 if ok else 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / LEDGER_NAME
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"ledger: {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
