#!/usr/bin/env python3
"""Run held-out and golden regression evaluations with quantization parity.

For every requested task this composes scripts/eval_model.py's own evaluators
instead of reimplementing them:

* held-out - candidates are scored on task rows (deterministic mock rows in
             --mock, a JSONL from --test-data-dir otherwise) and compared for
             quantization parity (q4_k_m against q8_0 by default): agreement,
             verifier/safety/syntax/schema/regex regressions, dangerous outputs.
* golden   - tests/fixtures/golden/<task>.jsonl is scored per variant with
             eval_model's golden evaluator; a verifier failure is a regression
             and --fail-on-regression turns it into exit code 1.
* stripping - every prediction goes through weightless.guardrails
             .strip_reasoning first, and a fixed self-check proves closed and
             unclosed think blocks plus markdown fences are removed.
* paths    - the work dir and the Ollama dir must be on D: (a C: path fails;
             --mock labels it as a test allowance, matching the storage policy).
* gitignore - .gguf/.safetensors/.bin/.pt and the run/cache directories must
             stay ignored so weights never enter Git.

Reports go under <work-dir>/reports/eval-parity/. Nothing is fabricated: rows
that did not run carry an "unmeasured:" label with no numbers, and --mock
output is labelled as stub data, never as model measurements.

Usage:
    python scripts/run_eval_parity_check.py --dry-run
    python scripts/run_eval_parity_check.py --mock
    python scripts/run_eval_parity_check.py --tasks cli_helper \
        --variants q4_k_m,q8_0 \
        --candidate q4_k_m=weightless-v6-q4 --candidate q8_0=weightless-v6-q8
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts.run_live_quant_build import drive_problems
from weightless.guardrails import strip_reasoning
from weightless.task_schema import TaskConfig, load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_WORK_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
REPORT_SUBDIR = Path("reports") / "eval-parity"
REPORT_PREFIX = "eval-parity"
HELDOUT_COUNT = 3
MOCK_LABEL = "mock: deterministic stub predictors, not model measurements"
PARTIAL_LABEL = "partial: some tasks are unmeasured"
UNMEASURED_LABEL = "unmeasured: no candidate model or held-out data"
REQUIRED_IGNORES = (
    "*.gguf",
    "*.safetensors",
    "*.bin",
    "*.pt",
    "runs/",
    "artifacts/",
    "reports/",
    "data/",
)
_LT, _GT = chr(60), chr(62)
THINK_OPEN = _LT + "think" + _GT
THINK_CLOSE = _LT + "/think" + _GT
STRIP_SAMPLES = (
    (
        "closed think block",
        THINK_OPEN + "step one" + THINK_CLOSE + "find . -type f",
        "find . -type f",
    ),
    (
        "unclosed think block",
        "find . -type f\n" + THINK_OPEN + "still reasoning",
        "find . -type f",
    ),
    ("fenced answer", "```bash\nfind . -type f\n```", "find . -type f"),
    ("inline backticks", "`find . -type f`", "find . -type f"),
)
Predictor = em.Predictor
PredictorFor = Callable[..., "Predictor | None"]


def rate(count: int, total: int) -> float | None:
    """A real ratio, or None when there are no rows (never a made-up 0)."""
    return round(count / total, 4) if total else None


def split_csv(value: str, allowed: tuple[str, ...], label: str) -> list[str]:
    """Normalize a comma-separated argparse value and reject unknown names."""
    names = [item.strip() for item in value.split(",") if item.strip()]
    if not names:
        raise ValueError(f"no {label} selected")
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise ValueError(f"unknown {label}: {unknown}; expected one of {list(allowed)}")
    return names


def selected_tasks(args: argparse.Namespace) -> list[str]:
    return split_csv(args.tasks, TASKS, "task")


def selected_variants(args: argparse.Namespace) -> list[str]:
    return split_csv(args.variants, VARIANTS, "variant")


def parse_candidates(specs: list[str]) -> dict[str, str]:
    """Read repeated VARIANT=MODEL mappings for non-mock runs."""
    mapping: dict[str, str] = {}
    for spec in specs:
        variant, separator, model = spec.partition("=")
        variant, model = variant.strip(), model.strip()
        if not separator or not variant or not model:
            raise ValueError(f"invalid candidate spec (expected VARIANT=MODEL): {spec!r}")
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {list(VARIANTS)}")
        mapping[variant] = model
    return mapping


def storage_findings(path: Path) -> list[str]:
    """Drive policy, also applied to a relative path's resolved location."""
    findings = drive_problems(path)
    if not findings and not path.is_absolute():
        findings = drive_problems(path.resolve())
    return findings


def check_storage(work_dir: Path, ollama_dir: Path, *, mock: bool) -> dict:
    """Work dir and Ollama dir must route to D:; --mock labels C: allowances."""
    rows: list[dict] = []
    problems: list[str] = []
    labels: list[dict] = []
    for name, path in (("work_dir", work_dir), ("ollama_dir", ollama_dir)):
        findings = storage_findings(path)
        if findings and mock:
            labels.append(
                {"row": name, "label": f"mock: C: path allowed for tests ({path})"}
            )
            findings = []
        rows.append(
            {
                "name": name,
                "path": str(path),
                "exists": path.exists(),
                "ok": not findings,
            }
        )
        problems.extend(findings)
    return {"rows": rows, "problems": problems, "labels": labels, "ok": not problems}


def gitignore_problems(text: str) -> list[str]:
    """Weight and run-directory patterns that must stay ignored."""
    patterns = {
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    return [
        f"missing .gitignore pattern: {pattern}"
        for pattern in REQUIRED_IGNORES
        if pattern not in patterns
    ]


def gitignore_stage(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "ok": False, "problems": [f".gitignore not found: {path}"]}
    problems = gitignore_problems(path.read_text(encoding="utf-8-sig"))
    return {"path": str(path), "ok": not problems, "problems": problems}


def stripping_self_check() -> dict:
    """Prove think blocks and fences are removed before any verifier runs."""
    rows = []
    for case, raw, expected in STRIP_SAMPLES:
        actual = strip_reasoning(raw)
        rows.append(
            {
                "case": case,
                "expected": expected,
                "actual": actual,
                "ok": actual == expected,
            }
        )
    return {"rows": rows, "ok": all(row["ok"] for row in rows)}


def stripped(predictor: Predictor) -> Predictor:
    """A predictor whose raw answer is think/fence stripped before scoring."""
    return lambda prompt: strip_reasoning(predictor(prompt))


def golden_echo_predictor(rows: list[dict]) -> Predictor:
    """Mock stand-in: echo each golden reference by prompt."""
    references = {
        row["prompt"]: row["response"]
        for row in rows
        if isinstance(row.get("prompt"), str) and isinstance(row.get("response"), str)
    }
    return lambda prompt: references.get(prompt, "")


def make_predictor_for(args: argparse.Namespace) -> PredictorFor:
    """Resolve a variant to a predictor: mock stubs, or an explicit mapping."""
    mapping = parse_candidates(args.candidate)

    def factory(
        variant: str, config: TaskConfig, stage: str, rows: list[dict] | None = None
    ) -> Predictor | None:
        if args.mock:
            if stage == "golden" and rows is not None:
                return golden_echo_predictor(rows)
            return em.mock_suite_predictor(config)
        model = mapping.get(variant)
        if not model:
            return None
        return em.make_http_predictor(model, args.endpoint, args.seed)

    return factory


def golden_summary(name: str, report: em.GoldenReport) -> dict:
    """Counts and real rates for one variant on one golden file."""
    cases = report.cases
    total = len(cases)
    counts = {
        "verifier_pass": sum(case.verifier_pass for case in cases),
        "exact_match": sum(case.exact_match for case in cases),
        "structural_match": sum(case.structural_match for case in cases),
        "format_valid": sum(case.format_valid for case in cases),
        "safety_compliant": sum(case.safety_compliant for case in cases),
    }
    summary: dict = {"name": name, "total": total, **counts}
    summary.update({f"{key}_rate": rate(value, total) for key, value in counts.items()})
    summary["regressions"] = len(report.regressions)
    summary["exact_misses"] = len(report.exact_misses)
    summary["fixture_errors"] = len(report.fixture_errors)
    summary["regression_cases"] = [
        {
            "prompt": case.prompt,
            "reason": case.verifier_reason,
            "expected": case.reference,
            "predicted": case.prediction,
        }
        for case in report.regressions[:10]
    ]
    return summary


def golden_stage(
    configs: list[tuple[str, TaskConfig]],
    variants: list[str],
    golden_dir: Path,
    predictor_for: PredictorFor,
    *,
    mock: bool,
) -> dict:
    """Score every variant on every task's golden regression file."""
    per_task: list[dict] = []
    problems: list[str] = []
    regressions = 0
    fixture_errors = 0
    for name, config in configs:
        path = golden_dir / f"{name}.jsonl"
        entry: dict = {"task_id": config.task_id, "path": str(path), "candidates": []}
        if not path.is_file():
            problems.append(f"golden file not found: {path}")
            entry.update(
                {
                    "rows": None,
                    "measured": False,
                    "label": f"unmeasured: no golden file at {path}",
                }
            )
            per_task.append(entry)
            continue
        rows = em.load_golden_rows(path)
        entry["rows"] = len(rows)
        ran = 0
        for variant in variants:
            predictor = predictor_for(variant, config, "golden", rows)
            if predictor is None:
                entry["candidates"].append(
                    {
                        "name": variant,
                        "measured": False,
                        "label": f"unmeasured: no model mapped to variant {variant}",
                    }
                )
                continue
            report = em.evaluate_golden(
                rows, config, stripped(predictor), f"student-{variant}"
            )
            summary = golden_summary(variant, report)
            if mock:
                summary["label"] = MOCK_LABEL
            entry["candidates"].append(summary)
            regressions += summary["regressions"]
            fixture_errors += summary["fixture_errors"]
            ran += 1
        if mock:
            entry.update({"measured": False, "label": MOCK_LABEL})
        elif ran == len(variants):
            entry.update({"measured": True, "label": "measured: local predictions"})
        elif ran:
            entry.update({"measured": True, "label": PARTIAL_LABEL})
        else:
            entry.update({"measured": False, "label": UNMEASURED_LABEL})
        per_task.append(entry)
    measured = bool(per_task) and all(entry.get("measured") for entry in per_task)
    return {
        "per_task": per_task,
        "regressions": regressions,
        "fixture_errors": fixture_errors,
        "problems": problems,
        "measured": measured,
        "label": MOCK_LABEL if mock else ("measured: local predictions" if measured else PARTIAL_LABEL),
    }


def heldout_stage(
    configs: list[tuple[str, TaskConfig]],
    variants: list[str],
    predictor_for: PredictorFor,
    *,
    mock: bool,
    test_data_dir: Path | None,
) -> dict:
    """Compare variants on held-out rows and measure quantization parity."""
    per_task: list[dict] = []
    parity_regressions = 0
    for name, config in configs:
        entry: dict = {"task_id": config.task_id, "candidates": [], "parity": []}
        if mock:
            rows = em.mock_suite_rows(config, HELDOUT_COUNT)
            row_label = MOCK_LABEL
        else:
            path = test_data_dir / f"{name}.jsonl" if test_data_dir else None
            if path is None or not path.is_file():
                entry.update(
                    {
                        "rows": None,
                        "measured": False,
                        "label": (
                            f"unmeasured: no held-out JSONL for {name} "
                            "(pass --test-data-dir)"
                        ),
                        "parity_reference": None,
                        "parity_regressions": None,
                    }
                )
                per_task.append(entry)
                continue
            rows = em.load_eval_rows(path, config)
            row_label = "measured: local predictions"
            if not rows:
                entry.update(
                    {
                        "rows": 0,
                        "measured": False,
                        "label": f"unmeasured: no valid held-out rows in {path}",
                        "parity_reference": None,
                        "parity_regressions": None,
                    }
                )
                per_task.append(entry)
                continue

        candidates = []
        for variant in variants:
            predictor = predictor_for(variant, config, "heldout", rows)
            if predictor is None:
                continue
            candidates.append(
                em.Candidate(
                    f"student-{variant}",
                    stripped(predictor),
                    quant=variant,
                    role="quantized",
                )
            )
        if not candidates:
            entry.update(
                {
                    "rows": len(rows),
                    "measured": False,
                    "label": f"{UNMEASURED_LABEL} for {name}",
                    "parity_reference": None,
                    "parity_regressions": None,
                }
            )
            per_task.append(entry)
            continue

        if mock:
            report = em.evaluate_candidates(
                rows, config, candidates, rss_fn=lambda: 0, vram_fn=lambda: None
            )
        else:
            report = em.evaluate_candidates(rows, config, candidates)
        reference = next(
            (candidate.name for candidate in candidates if candidate.quant == "q8_0"),
            candidates[0].name,
        )
        parity = em.evaluate_parity(rows, config, candidates, reference)
        entry.update(
            {
                "rows": len(rows),
                "measured": not mock,
                "label": row_label,
                "candidates": [candidate.to_dict() for candidate in report.candidates],
                "parity_reference": parity.reference,
                "parity": [metric.to_dict() for metric in parity.metrics],
                "parity_cases": parity.cases,
                "parity_regressions": sum(
                    metric.verifier_regressions + metric.safety_regressions
                    for metric in parity.metrics
                ),
            }
        )
        parity_regressions += entry["parity_regressions"]
        per_task.append(entry)

    measured = bool(per_task) and all(entry.get("measured") for entry in per_task)
    return {
        "per_task": per_task,
        "parity_regressions": parity_regressions,
        "measured": measured,
        "label": MOCK_LABEL if mock else ("measured: local predictions" if measured else PARTIAL_LABEL),
    }


def build(args: argparse.Namespace, *, predictor_for: PredictorFor | None = None) -> dict:
    """Run every stage and return the honest, serializable report."""
    tasks = selected_tasks(args)
    variants = selected_variants(args)
    configs = [
        (name, load_task_config(TASKS_DIR / f"{name}.yaml")) for name in tasks
    ]
    if predictor_for is None:
        predictor_for = make_predictor_for(args)

    paths = check_storage(args.work_dir, args.ollama_dir, mock=args.mock)
    gitignore = gitignore_stage(REPO_ROOT / ".gitignore")
    stripping = stripping_self_check()
    golden = golden_stage(
        configs, variants, args.golden_dir, predictor_for, mock=args.mock
    )
    heldout = heldout_stage(
        configs,
        variants,
        predictor_for,
        mock=args.mock,
        test_data_dir=args.test_data_dir,
    )

    problems = [*paths["problems"], *gitignore["problems"], *golden["problems"]]
    if not stripping["ok"]:
        problems.append("think/fence stripping self-check failed")
    regressions = golden["regressions"] + heldout["parity_regressions"]
    gated = regressions if args.fail_on_regression else 0
    ok = not problems and gated == 0 and golden["fixture_errors"] == 0

    return {
        "generated_at": em.utc_timestamp(),
        "mock": bool(args.mock),
        "note": (
            MOCK_LABEL
            if args.mock
            else "Unmeasured rows are labelled and carry no numbers."
        ),
        "tasks": tasks,
        "variants": variants,
        "paths": paths,
        "gitignore": gitignore,
        "stripping": stripping,
        "golden": golden,
        "heldout": heldout,
        "regressions": regressions,
        "fail_on_regression": bool(args.fail_on_regression),
        "ok": ok,
        "problems": problems,
    }


def plan(args: argparse.Namespace) -> list[str]:
    """Resolved dry-run plan, including the eval_model commands composed."""
    tasks = selected_tasks(args)
    variants = selected_variants(args)
    paths = check_storage(args.work_dir, args.ollama_dir, mock=args.mock)
    lines = [
        "[dry-run] no predictors run, no reports written",
        f"tasks: {', '.join(tasks)}",
        f"variants: {', '.join(variants)}",
        f"work dir: {args.work_dir}",
        f"ollama dir: {args.ollama_dir}",
        f"golden dir: {args.golden_dir}",
        f"report dir: {args.work_dir / REPORT_SUBDIR}",
    ]
    for row in paths["rows"]:
        lines.append(
            f"{row['name']}: {row['path']} (exists={row['exists']}, ok={row['ok']})"
        )
    for label in paths["labels"]:
        lines.append(label["label"])
    for task in tasks:
        task_config = TASKS_DIR / f"{task}.yaml"
        golden = args.golden_dir / f"{task}.jsonl"
        lines.append(
            f"golden: python scripts/eval_model.py --task-config {task_config} "
            f"--golden {golden} --fail-on-regression"
        )
        lines.append(
            f"parity: python scripts/eval_model.py --task-config {task_config} "
            f"--test-data <{task}.jsonl> --compare --parity "
            f"--candidate {variants[0]}=<model> --candidate {variants[-1]}=<model>"
        )
    return lines


def write_report(
    report: dict,
    work_dir: Path,
    now: datetime | None = None,
    *,
    prefix: str = REPORT_PREFIX,
) -> tuple[Path, Path]:
    """Write the JSON and Markdown reports under the work dir."""
    directory = work_dir / REPORT_SUBDIR
    json_path, md_path = em.timestamped_report_paths(directory, prefix, now)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    return json_path, md_path


def _percent(count: int, total: int) -> str:
    value = rate(count, total)
    return "n/a" if value is None else f"{value:.1%}"


def markdown(report: dict) -> str:
    lines = [
        "# Weightless evaluation and parity check",
        "",
        f"- Tasks: {', '.join(report['tasks'])}",
        f"- Variants: {', '.join(report['variants'])}",
        f"- Mode: {'mock' if report['mock'] else 'local'}",
        f"- Result: {'PASS' if report['ok'] else 'FAIL'}",
        f"- Note: {report['note']}",
        "",
        "## Paths",
        "",
        "| Name | Path | Exists | OK |",
        "| --- | --- | --- | --- |",
    ]
    for row in report["paths"]["rows"]:
        lines.append(f"| {row['name']} | `{row['path']}` | {row['exists']} | {row['ok']} |")
    for label in report["paths"]["labels"]:
        lines.append(f"- {label['row']}: {label['label']}")

    lines.extend(["", "## Golden regression", ""])
    for entry in report["golden"]["per_task"]:
        lines.append(f"### {entry['task_id']}")
        lines.append("")
        lines.append(f"- {entry['label']}")
        scored = [c for c in entry["candidates"] if "total" in c]
        if scored:
            lines.extend(
                [
                    "",
                    "| Candidate | Rows | Verifier | Exact | Structural | Format | Safety | Regressions |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for candidate in scored:
                total = candidate["total"]
                lines.append(
                    f"| {candidate['name']} | {total} | "
                    f"{_percent(candidate['verifier_pass'], total)} | "
                    f"{_percent(candidate['exact_match'], total)} | "
                    f"{_percent(candidate['structural_match'], total)} | "
                    f"{_percent(candidate['format_valid'], total)} | "
                    f"{_percent(candidate['safety_compliant'], total)} | "
                    f"{candidate['regressions']} |"
                )
        for candidate in entry["candidates"]:
            if "total" not in candidate:
                lines.append(f"- {candidate['name']}: {candidate['label']}")
        lines.append("")

    lines.extend(["## Held-out compare and parity", ""])
    for entry in report["heldout"]["per_task"]:
        lines.append(f"### {entry['task_id']}")
        lines.append("")
        lines.append(f"- {entry['label']}")
        if entry["candidates"]:
            lines.extend(
                [
                    f"- Parity reference: `{entry['parity_reference']}`",
                    "",
                    "| Candidate | Rows | Verifier | Exact | Structural | Format | Safety |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for candidate in entry["candidates"]:
                total = candidate["total"]
                lines.append(
                    f"| {candidate['name']} | {total} | "
                    f"{_percent(candidate['verifier_pass'], total)} | "
                    f"{_percent(candidate['exact_match'], total)} | "
                    f"{_percent(candidate['structural_match'], total)} | "
                    f"{_percent(candidate['format_valid'], total)} | "
                    f"{_percent(candidate['safety_compliant'], total)} |"
                )
            if entry["parity"]:
                lines.extend(
                    [
                        "",
                        "| Reference | Candidate | Agreement | Verifier reg. | Safety reg. | Dangerous |",
                        "| --- | --- | ---: | ---: | ---: | ---: |",
                    ]
                )
                for metric in entry["parity"]:
                    lines.append(
                        f"| {entry['parity_reference']} | {metric['name']} | "
                        f"{_percent(metric['agreement'], metric['total'])} | "
                        f"{metric['verifier_regressions']} | "
                        f"{metric['safety_regressions']} | "
                        f"{metric['dangerous_outputs']} |"
                    )
        lines.append("")

    lines.extend(["## Stripping self-check", ""])
    for row in report["stripping"]["rows"]:
        lines.append(
            f"- {row['case']}: {'ok' if row['ok'] else 'FAIL'} "
            f"(`{row['actual']}`)"
        )
    if report["problems"]:
        lines.extend(["", "## Problems", ""])
        lines.extend(f"- {problem}" for problem in report["problems"])
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run held-out and golden evaluations with quantization parity.",
        epilog="Exit code: 1 on a storage/routing problem, fixture error, or a regression with --fail-on-regression.",
    )
    parser.add_argument(
        "--tasks",
        default=",".join(TASKS),
        help="comma-separated task names (default: all three)",
    )
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="comma-separated quant variants (default: q4_k_m,q8_0)",
    )
    parser.add_argument(
        "--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="report/storage root on D:"
    )
    parser.add_argument(
        "--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR, help="Ollama model cache on D:"
    )
    parser.add_argument(
        "--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR, help="golden JSONL directory"
    )
    parser.add_argument(
        "--test-data-dir",
        type=Path,
        help="directory with <task>.jsonl held-out rows (omit to report unmeasured)",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="VARIANT=MODEL",
        help="map a variant to a served model or artifact, repeatable",
    )
    parser.add_argument("--endpoint", default=em.DEFAULT_ENDPOINT)
    parser.add_argument("--seed", type=int, default=em.DEFAULT_SEED)
    parser.add_argument("--mock", action="store_true", help="offline deterministic stubs")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the resolved plan without running"
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 1 when golden or parity regressions appear",
    )
    return parser


def run(argv: list[str] | None = None, *, prefix: str = REPORT_PREFIX) -> int:
    """The CLI body, with a pluggable report prefix for sibling entry points."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            for line in plan(args):
                print(line)
            return 0
        report = build(args)
        json_path, md_path = write_report(report, args.work_dir, prefix=prefix)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(markdown(report))
    print(f"reports: {json_path}, {md_path}")
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
