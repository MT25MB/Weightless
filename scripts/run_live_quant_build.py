#!/usr/bin/env python3
"""Orchestrate a live quantization build across tasks and variants.

Stages, in order:

* paths      - the work dir and Ollama dir must be routed to D: (a C: path is
               a failure; in --mock it is a labelled allowance for tests).
* teacher    - the local Ollama endpoint must list the configured teacher
               (qwen3.8:27b). In --mock this is labelled, not called.
* pipeline   - one scripts/run_pipeline.py run per task, all writing under
               <work-dir>/build/<task>. --mock runs it in-process with --mock;
               a real run spawns it with the task config.
* filter_audit - every JSONL the pipeline produced is re-gated with the task
               RowValidator, so the orchestrator proves the deterministic
               rules held (single line, length, fences, allow-list, JSON
               schema, regex assertions).
* export     - Q4_K_M and Q8_0 exports. --mock writes fixture
               variants.json/quantize_plan.json marked planned (no sizes);
               a real run invokes scripts/export_quant.py.

The report goes under the work dir, never on C: outside --mock.

Usage:
    python scripts/run_live_quant_build.py --dry-run
    python scripts/run_live_quant_build.py --mock --work-dir C:\\temp\\wlb
    python scripts/run_live_quant_build.py --tasks cli_helper --count 20
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path, PurePath

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import run_pipeline
from scripts.filter_data import RowValidator
from scripts.generate_data import list_teacher_models
from weightless.task_schema import load_task_config, load_teacher_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_WORK_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_COUNT = 20
REPORT_NAME = "live-quant-build.json"
STAGES = ("paths", "teacher", "pipeline", "filter_audit", "export")
ALLOWED_DRIVES = ("D:",)


WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):(?:[\\/]|$)")


def drive_problems(path: PurePath, allowed: tuple[str, ...] = ALLOWED_DRIVES) -> list[str]:
    """Absolute Windows paths must be on an allowed drive; other shapes pass.

    pathlib has no drive concept on POSIX, so an explicit ``C:\\``/``D:\\``
    prefix is honoured from the text too: the storage policy is enforced
    identically on CI and on the workstation.
    """
    drive = path.drive.upper()
    if not drive:
        match = WINDOWS_DRIVE_RE.match(str(path))
        drive = f"{match.group(1).upper()}:" if match else ""
    if not drive:
        return []
    return [] if drive in allowed else [f"{path}: routed to {drive}, not {list(allowed)}"]


def check_paths(work_dir: Path, ollama_dir: Path, *, mock: bool) -> dict:
    rows = []
    problems = []
    labels = []
    for name, path in (("work_dir", work_dir), ("ollama_dir", ollama_dir)):
        findings = drive_problems(path)
        if findings and mock:
            labels.append({"row": name, "label": f"mock: C: path allowed for tests ({path})"})
            findings = []
        rows.append({"name": name, "path": str(path), "ok": not findings})
        problems.extend(findings)
    return {"rows": rows, "problems": problems, "labels": labels, "ok": not problems}


def check_teacher(*, mock: bool, endpoint: str | None = None) -> dict:
    if mock:
        return {
            "ok": True,
            "label": "unmeasured: mock teacher (endpoint not called)",
            "models": [],
        }
    teacher = load_teacher_config()
    try:
        models = list_teacher_models(endpoint or teacher.endpoint)
    except Exception as exc:  # noqa: BLE001 - report, never abort the build
        return {"ok": False, "problem": f"teacher endpoint unreachable: {exc}", "models": []}
    wanted = teacher.model.split(":", 1)[0]
    present = any(model.split(":", 1)[0] == wanted for model in models)
    return {
        "ok": present,
        "problem": None if present else f"teacher {teacher.model} is not served",
        "models": models,
        "num_ctx": teacher.num_ctx,
    }


def run_pipeline_stage(
    tasks: list[str],
    work_dir: Path,
    count: int,
    *,
    mock: bool,
    runner=subprocess.run,
    in_process=run_pipeline.main,
) -> dict:
    build_dir = work_dir / "build"
    rows = []
    problems = []
    for task in tasks:
        task_dir = build_dir / task
        args = [
            "--task-config", str(TASKS_DIR / f"{task}.yaml"),
            "--count", str(count),
            "--work-dir", str(task_dir),
            "--report-dir", str(task_dir / "reports"),
        ]
        if mock:
            try:
                exit_code = in_process(["--mock", *args])
            except SystemExit as exc:  # the pipeline's own argparse errors
                exit_code = exc.code if isinstance(exc.code, int) else 1
            command = None
        else:
            command = [sys.executable, str(REPO_ROOT / "scripts" / "run_pipeline.py"), *args]
            try:
                exit_code = runner(command, cwd=REPO_ROOT, check=False).returncode
            except (OSError, subprocess.SubprocessError) as exc:
                rows.append({"task": task, "exit": None, "command": command, "label": f"unmeasured: could not run ({exc})"})
                problems.append(f"{task}: {exc}")
                continue
        rows.append({"task": task, "exit": exit_code, "command": command, "task_dir": str(task_dir)})
        if exit_code != 0:
            problems.append(f"{task}: pipeline exited {exit_code}")
    return {"rows": rows, "problems": problems, "ok": not problems}


def filter_audit(tasks: list[str], work_dir: Path) -> dict:
    """Re-gate every produced JSONL row with its task's deterministic rules."""
    rows = []
    problems = []
    for task in tasks:
        config = load_task_config(TASKS_DIR / f"{task}.yaml")
        validator = RowValidator(config, dedupe=False)
        files = sorted((work_dir / "build" / task).rglob("*.jsonl"))
        checked = failed = 0
        reasons: dict[str, int] = {}
        for path in files:
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    failed += 1
                    reasons["invalid_json_line"] = reasons.get("invalid_json_line", 0) + 1
                    continue
                checked += 1
                reason = validator.validate(row) if isinstance(row, dict) else "not_an_object"
                if reason is not None:
                    failed += 1
                    base = reason.split(":", 1)[0]
                    reasons[base] = reasons.get(base, 0) + 1
        entry = {
            "task": task,
            "files": len(files),
            "checked": checked,
            "failed": failed,
            "reasons": dict(sorted(reasons.items())),
        }
        if not files:
            entry["label"] = f"unmeasured: no dataset output for {task}"
        elif failed:
            problems.append(f"{task}: {failed} row(s) failed the deterministic rules {entry['reasons']}")
        rows.append(entry)
    return {"rows": rows, "problems": problems, "ok": not problems}


def export_stage(
    variants: list[str], work_dir: Path, *, mock: bool, runner=subprocess.run
) -> dict:
    out_dir = work_dir / "artifacts" / "live-build"
    if mock:
        out_dir.mkdir(parents=True, exist_ok=True)
        variants_payload = {
            "schema_version": 2,
            "generated_by": "scripts/run_live_quant_build.py",
            "mock": True,
            "variants": [
                {
                    "quant_type": variant,
                    "quant_profile": variant.upper(),
                    "out_dir": str(out_dir / variant),
                    "export_status": "planned",
                    "quantization_status": "planned",
                    "artifact_bytes": None,
                    "output_file_size": None,
                    "label": f"unmeasured: {variant} planned in mock mode",
                }
                for variant in variants
            ],
        }
        (out_dir / "variants.json").write_text(json.dumps(variants_payload, indent=2) + "\n", encoding="utf-8")
        plans = []
        for variant in variants:
            plan_dir = out_dir / variant
            plan_dir.mkdir(parents=True, exist_ok=True)
            plan = {
                "quant_type": variant,
                "status": "planned",
                "command": ["llama-quantize", "<f16.gguf>", f"<{variant}.gguf>", variant.upper()],
                "output_file_size": None,
            }
            (plan_dir / "quantize_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            plans.append(str(plan_dir / "quantize_plan.json"))
        return {"ok": True, "mock": True, "out_dir": str(out_dir), "variants": variants, "plans": plans}
    command = [
        sys.executable, str(REPO_ROOT / "scripts" / "export_quant.py"),
        "--variants", *variants,
        "--out-dir", str(out_dir),
        "--execute",
    ]
    try:
        completed = runner(command, cwd=REPO_ROOT, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "mock": False, "problem": str(exc), "command": command}
    return {"ok": completed.returncode == 0, "mock": False, "command": command, "exit": completed.returncode}


def build(args: argparse.Namespace, *, runner=subprocess.run, in_process=run_pipeline.main) -> dict:
    stages: dict[str, dict] = {}
    stages["paths"] = check_paths(args.work_dir, args.ollama_dir, mock=args.mock)
    stages["teacher"] = check_teacher(mock=args.mock)
    stages["pipeline"] = run_pipeline_stage(
        args.tasks, args.work_dir, args.count, mock=args.mock, runner=runner, in_process=in_process
    )
    stages["filter_audit"] = filter_audit(args.tasks, args.work_dir)
    stages["export"] = export_stage(args.variants, args.work_dir, mock=args.mock, runner=runner)
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_live_quant_build.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "variants": args.variants,
        "work_dir": str(args.work_dir),
        "ollama_dir": str(args.ollama_dir),
        "stages": stages,
        "summary": {
            stage: ("ok" if entry.get("ok") else "failed") for stage, entry in stages.items()
        },
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Orchestrate a live quantization build across tasks and variants."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--mock", action="store_true", help="offline deterministic build")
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
    if args.count < 1:
        parser.error("--count must be >= 1")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: work_dir={args.work_dir} ollama_dir={args.ollama_dir} (D: required unless --mock)")
        print(f"teacher: check the Ollama endpoint serves {load_teacher_config().model} at num_ctx {load_teacher_config().num_ctx}")
        for task in args.tasks:
            print(f"pipeline: {task} -> {args.work_dir / 'build' / task} ({args.count} rows)")
        print(f"filter_audit: re-gate every produced JSONL row for {args.tasks}")
        print(f"export: {args.variants} -> {args.work_dir / 'artifacts' / 'live-build'}")
        return 0

    report = build(args)
    for stage, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        detail = ""
        if stage == "paths":
            detail = "; ".join(entry["problems"]) or "all routed to an allowed drive"
            if entry["labels"]:
                detail += f" ({len(entry['labels'])} mock allowance(s))"
        elif stage == "teacher":
            detail = entry.get("label") or entry.get("problem") or f"{len(entry.get('models') or [])} model(s)"
        elif stage == "pipeline":
            detail = ", ".join(f"{row['task']}={row['exit']}" for row in entry["rows"])
        elif stage == "filter_audit":
            detail = ", ".join(
                f"{row['task']}:{row['checked']} rows/{row['failed']} failed" for row in entry["rows"]
            )
        elif stage == "export":
            detail = entry.get("out_dir") or entry.get("problem") or f"exit={entry.get('exit')}"
        print(f"{marker}  {stage:<12} {detail}")
    print("live quant build complete" if report["ok"] else "live quant build FAILED")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = args.work_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
