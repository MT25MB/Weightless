#!/usr/bin/env python3
"""Compare two evaluation runs and report gatekeeper regressions.

Reads JSON reports from eval_model.py (per_example rows) or JSONL reports from
run_ollama_eval.py, matches rows by normalized prompt, and classifies each
prompt as newly broken, newly fixed or unchanged. With --fail-on-regression it
exits non-zero when any prompt flips from pass to fail.

Usage:
    python scripts/diff_eval_runs.py `
        --baseline-run artifacts/benchmarks/error-audit/cli-q4.json `
        --candidate-run artifacts/benchmarks/error-audit/cli-q4-retry.json
    python scripts/diff_eval_runs.py --baseline-run a.jsonl --candidate-run b.jsonl --fail-on-regression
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


def clean(text: object) -> str:
    return normalize_prompt(strip_think_tags(text)) if isinstance(text, str) else ""


def load_run(path: Path) -> dict[str, dict]:
    """Map normalized prompt -> verdict for a JSON or JSONL evaluation run."""
    run: dict[str, dict] = {}
    if path.suffix.casefold() == ".jsonl":
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = clean(row.get("prompt"))
            if not key:
                continue
            run[key] = {
                "output": strip_think_tags(str(row.get("output", ""))),
                "guardrail": row.get("guardrail", "pass") == "pass",
                "think_stripped": bool(row.get("think_stripped", False)),
            }
        return run
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = payload.get("per_example") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise TypeError(f"{path}: expected per_example rows (eval_model report)")
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = clean(row.get("prompt"))
        if not key:
            continue
        run[key] = {
            "output": strip_think_tags(str(row.get("student", ""))),
            "guardrail": bool(row.get("student_verifier_pass")),
            "think_stripped": bool(row.get("student_think_stripped", False)),
        }
    return run


def diff_runs(baseline: dict[str, dict], candidate: dict[str, dict]) -> dict:
    """Classify every shared prompt and list prompts unique to one run."""
    shared = sorted(set(baseline) & set(candidate))
    newly_broken = [
        key
        for key in shared
        if baseline[key]["guardrail"] and not candidate[key]["guardrail"]
    ]
    newly_fixed = [
        key
        for key in shared
        if not baseline[key]["guardrail"] and candidate[key]["guardrail"]
    ]
    think_changed = [
        key
        for key in shared
        if baseline[key]["think_stripped"] != candidate[key]["think_stripped"]
    ]
    return {
        "shared_prompts": len(shared),
        "newly_broken": newly_broken,
        "newly_fixed": newly_fixed,
        "unchanged_pass": sum(
            1
            for key in shared
            if baseline[key]["guardrail"] and candidate[key]["guardrail"]
        ),
        "unchanged_fail": sum(
            1
            for key in shared
            if not baseline[key]["guardrail"] and not candidate[key]["guardrail"]
        ),
        "only_in_baseline": sorted(set(baseline) - set(candidate)),
        "only_in_candidate": sorted(set(candidate) - set(baseline)),
        "think_stripping_changed": think_changed,
        "regressions": bool(newly_broken),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diff two evaluation runs and flag regressions."
    )
    parser.add_argument("--baseline-run", required=True, type=Path)
    parser.add_argument("--candidate-run", required=True, type=Path)
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 1 when a prompt flips from pass to fail",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the inputs and print the plan without diffing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in (args.baseline_run, args.candidate_run):
        if not path.is_file():
            parser.error(f"run report not found: {path}")
    if args.dry_run:
        print(
            f"[dry-run] would diff {args.baseline_run} against {args.candidate_run}"
        )
        return 0
    try:
        baseline = load_run(args.baseline_run)
        candidate = load_run(args.candidate_run)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = diff_runs(baseline, candidate)
    print(json.dumps(report, indent=2))
    if args.fail_on_regression and report["regressions"]:
        print(
            f"error: {len(report['newly_broken'])} prompt(s) regressed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
