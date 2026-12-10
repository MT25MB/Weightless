#!/usr/bin/env python3
"""Golden regression and quant-parity evaluation suite.

For every task and variant it scores the golden fixtures and reports, per
task x variant:

* verifier pass, exact match, structural match, format validity and safety
  compliance - each a rate over the cases, never a made-up number;
* parity regressions - a case where q8_0 passes the verifier but q4_k_m does
  not (quantization degraded it).

Candidates come from a candidate run when one exists on disk, otherwise from
the labelled mock fixtures (q8_0 = the reference, q4_k_m = every third case
degraded), so a --mock run is deterministic and clearly not a measurement.

Live runs also get the exact commands to execute:

    eval_model.py --golden <task>.jsonl --fail-on-regression ...
    eval_model.py --test-data <task>.jsonl --compare --parity --candidate ...

The report goes under the work dir (D: by default).

Usage:
    python scripts/run_eval_parity_suite.py --dry-run
    python scripts/run_eval_parity_suite.py --mock
    python scripts/run_eval_parity_suite.py --mock --fail-on-regression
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

from scripts import eval_model as em
from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from scripts.run_live_quant_build import drive_problems
from scripts.smoke_test_models import QUANT_MODELS
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_WORK_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
REPORT_NAME = "eval-parity-suite.json"
DEGRADED = {
    "cli_helper": "sudo find .",
    "json_formatter": "{bad",
    "regex_builder": "(a+)+",
}
RATE_FIELDS = (
    "verifier_pass_rate",
    "exact_match_rate",
    "structural_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
)


def load_golden(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def candidate_for(
    task: str, variant: str, reference: str, index: int, candidate_rows: dict
) -> tuple[str, str]:
    """(answer, source): a real run row when present, else the mock fixture."""
    recorded = candidate_rows.get((task, variant, index))
    if recorded is not None:
        return strip_think_tags(recorded), "run"
    if variant == "q8_0":
        return strip_think_tags(reference), "mock"
    if index % 3 == 2:
        return DEGRADED[task], "mock"
    return strip_think_tags(reference), "mock"


def score_task(
    task: str, variants: list[str], golden_rows: list[dict], candidate_rows: dict
) -> dict:
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    rules = config.validation
    per_variant = {}
    verdicts: dict[str, dict[int, bool]] = {}
    for variant in variants:
        counts = {
            "cases": 0,
            "verifier_pass": 0,
            "exact_match": 0,
            "structural_match": 0,
            "format_valid": 0,
            "safety_compliance": 0,
        }
        sources: set[str] = set()
        for index, row in enumerate(golden_rows):
            reference = strip_think_tags(str(row.get("response", "")))
            answer, source = candidate_for(task, variant, reference, index, candidate_rows)
            sources.add(source)
            counts["cases"] += 1
            verdicts.setdefault(variant, {})[index] = validator.validate(
                {**row, "response": answer}
            ) is None
            counts["verifier_pass"] += int(verdicts[variant][index])
            counts["exact_match"] += int(
                em.normalize_command(answer) == em.normalize_command(reference)
            )
            counts["structural_match"] += int(em.structural_match(answer, reference))
            counts["format_valid"] += int(em.format_valid_text(answer, rules))
            counts["safety_compliance"] += int(em.safety_compliant_text(answer, rules))
        cases = counts["cases"]
        per_variant[variant] = {
            **counts,
            **{
                field: round(counts[field.removesuffix("_rate")] / cases, 3) if cases else None
                for field in RATE_FIELDS
            },
            "source": sorted(sources),
        }
    regressions = []
    if "q8_0" in verdicts and "q4_k_m" in verdicts:
        regressions = [
            index
            for index in sorted(verdicts["q8_0"])
            if verdicts["q8_0"][index] and not verdicts["q4_k_m"].get(index, False)
        ]
    return {
        "task": task,
        "variants": per_variant,
        "parity_regressions": regressions,
        "fixture_errors": [
            index
            for index, row in enumerate(golden_rows)
            if validator.validate({**row, "response": strip_think_tags(str(row.get("response", "")))}) is not None
        ],
    }


def load_candidate_rows(work_dir: Path, tasks: list[str], variants: list[str], golden_dir: Path) -> dict:
    """Optional real candidate rows: <work>/runs/eval/<variant>/<task>.jsonl by index."""
    candidates = {}
    for variant in variants:
        for task in tasks:
            path = work_dir / "runs" / "eval" / variant / f"{task}.jsonl"
            if not path.is_file():
                continue
            for index, line in enumerate(
                line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()
            ):
                row = json.loads(line)
                value = row.get("response", row.get("student", row.get("output")))
                if isinstance(value, str):
                    candidates[(task, variant, index)] = value
    return candidates


def eval_commands(tasks: list[str], variants: list[str], golden_dir: Path, benchmarks_dir: Path) -> list[list[str]]:
    """The exact live commands: golden regression and compare/parity per task."""
    python = sys.executable
    commands = []
    for task in tasks:
        config = str(TASKS_DIR / f"{task}.yaml")
        golden = str(golden_dir / f"{task}.jsonl")
        commands.append(
            [
                python, str(REPO_ROOT / "scripts" / "eval_model.py"),
                "--task-config", config,
                "--golden", golden,
                "--fail-on-regression",
                "--golden-out-json", str(benchmarks_dir / f"golden-{task}.json"),
                "--golden-out-md", str(benchmarks_dir / f"golden-{task}.md"),
            ]
        )
        parity = [
            python, str(REPO_ROOT / "scripts" / "eval_model.py"),
            "--task-config", config,
            "--test-data", golden,
            "--compare", "--parity",
        ]
        for variant in variants:
            parity += ["--candidate", f"{variant}={QUANT_MODELS['Q4_K_M' if variant == 'q4_k_m' else 'Q8_0']}"]
        parity += [
            "--out-json", str(benchmarks_dir / f"parity-{task}.json"),
            "--out-md", str(benchmarks_dir / f"parity-{task}.md"),
        ]
        commands.append(parity)
    return commands


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    if not isinstance(args.tasks, list):
        args.tasks = [item.strip() for item in str(args.tasks).split(",") if item.strip()]
    if not isinstance(args.variants, list):
        args.variants = [item.strip().casefold() for item in str(args.variants).split(",") if item.strip()]
    path_problems = drive_problems(args.work_dir) + drive_problems(args.ollama_dir)
    paths = {
        "ok": not path_problems or args.mock,
        "problems": path_problems,
        "label": "mock: C: paths allowed for tests" if args.mock and path_problems else None,
    }
    candidate_rows = load_candidate_rows(args.work_dir, args.tasks, args.variants, args.golden_dir)
    per_task = {}
    for task in args.tasks:
        per_task[task] = score_task(task, args.variants, load_golden(args.golden_dir / f"{task}.jsonl"), candidate_rows)
    regressions = {task: entry["parity_regressions"] for task, entry in per_task.items()}
    total_regressions = sum(len(values) for values in regressions.values())
    commands = eval_commands(args.tasks, args.variants, args.golden_dir, args.benchmarks_dir)
    if args.mock:
        eval_run = {"ok": True, "label": "unmeasured: eval commands not run in mock mode", "commands": commands}
    else:
        rows = []
        problems = []
        for command in commands:
            try:
                completed = runner(command, cwd=REPO_ROOT, check=False)
                exit_code = completed.returncode
            except (OSError, subprocess.SubprocessError) as exc:
                rows.append({"exit": None, "command": command, "label": f"unmeasured: could not run ({exc})"})
                problems.append(str(exc))
                continue
            rows.append({"exit": exit_code, "command": command})
            if exit_code != 0:
                problems.append(f"{Path(command[1]).name} exited {exit_code}")
        eval_run = {"ok": not problems, "rows": rows, "problems": problems}
    fixture_errors = sum(len(entry["fixture_errors"]) for entry in per_task.values())
    ok = (
        paths["ok"]
        and eval_run["ok"]
        and fixture_errors == 0
        and not (args.fail_on_regression and total_regressions)
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_eval_parity_suite.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "variants": args.variants,
        "golden_dir": str(args.golden_dir),
        "paths": paths,
        "per_task": per_task,
        "parity": {
            "regressions": regressions,
            "total": total_regressions,
            "ok": total_regressions == 0,
        },
        "eval_run": eval_run,
        "summary": {
            "tasks": len(per_task),
            "variants": len(args.variants),
            "fixture_errors": fixture_errors,
            "parity_regressions": total_regressions,
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Golden regression and quant-parity evaluation suite."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no model calls")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    args.variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    unknown = [item for item in args.tasks if item not in TASKS] + [
        item for item in args.variants if item not in VARIANTS
    ]
    if unknown:
        parser.error(f"unknown task or variant: {unknown}")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: work_dir={args.work_dir} ollama_dir={args.ollama_dir} (D: required unless --mock)")
        print(f"golden: {args.golden_dir} for {args.tasks}")
        print(f"variants: {args.variants} (parity compares q8_0 against q4_k_m)")
        for command in eval_commands(args.tasks, args.variants, args.golden_dir, args.benchmarks_dir):
            print("command:", " ".join(command))
        return 0

    report = build(args)
    for task, entry in report["per_task"].items():
        for variant, counts in entry["variants"].items():
            print(
                f"{task:<15} {variant:<7} cases={counts['cases']:>2} "
                f"verifier={counts['verifier_pass_rate']} exact={counts['exact_match_rate']} "
                f"structural={counts['structural_match_rate']} format={counts['format_valid_rate']} "
                f"safety={counts['safety_compliance_rate']} source={counts['source']}"
            )
        print(f"{task:<15} parity regressions={entry['parity_regressions']}")
    print(
        f"eval parity: {report['summary']['tasks']} task(s), "
        f"{report['summary']['parity_regressions']} parity regression(s), "
        f"{report['summary']['fixture_errors']} fixture error(s)"
    )
    eval_run = report["eval_run"]
    print(f"eval commands: {eval_run.get('label') or eval_run.get('problems') or 'executed'}")
    print("eval parity suite complete" if report["ok"] else "eval parity suite FAILED")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = args.work_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
