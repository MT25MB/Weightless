#!/usr/bin/env python3
"""Run the full Weightless distillation pipeline in one command.

Stages: generate -> filter -> split -> train -> evaluate -> export -> benchmark.
All stages call the same core functions as the individual scripts, with clear
logging and explicit artifact paths. --mock keeps every stage fully offline.

Usage:
    python scripts/run_pipeline.py --work-dir runs/demo --count 20 --mock
    python scripts/run_pipeline.py --work-dir runs/full --count 500 \
        --base-model /models/tiny-base --quant-type q4_k_m
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import bench_targets as bt
from scripts import eval_model as em
from scripts import export_quant as eq
from scripts import generate_data as gd
from scripts import train_student as ts
from scripts.filter_data import RowValidator, filter_jsonl
from weightless.storage import drive_problems
from weightless.task_schema import (
    DEFAULT_TASK_CONFIG_PATH,
    DEFAULT_TEACHER_CONFIG_PATH,
    load_targets_config,
    load_task_config,
    load_teacher_config,
)

STAGES = 7
DEFAULT_WORK_DIR = Path("runs/pipeline")
SMOKE_WORK_DIR = Path("runs/smoke")
# Task-correct offline answers; "shell" varies with the prompt (see MOCK_RULES).
MOCK_TASK_RESPONSES = {
    "shell": None,
    "json": (
        '{"event": "login", "user": "alice", "ip": "10.0.0.5", '
        '"timestamp": "2026-12-05T14:32:00Z"}'
    ),
    "regex": r"^[a-z]+$",
}


def check_work_dir(work_dir: Path, *, mock: bool) -> list[str]:
    """A real run must route to D:; --mock labels a C: allowance for tests."""
    problems = drive_problems(work_dir)
    if problems and mock:
        print(f"mock: C: path allowed for tests ({work_dir})", file=sys.stderr)
        return []
    return problems


def task_mock_response(config):
    """Offline teacher stand-in that respects the task's answer shape."""
    response = MOCK_TASK_RESPONSES[config.task_type]
    if response is None:
        return gd.deterministic_mock_response
    return lambda prompt: response


def task_mock_predictor(config):
    """Offline student stand-in that respects the task's answer shape."""
    if config.task_type == "shell":
        return em.make_mock_predictors()[1]
    response = MOCK_TASK_RESPONSES[config.task_type]
    return lambda prompt: response


@dataclass
class PipelinePaths:
    work_dir: Path
    raw: Path
    clean: Path
    rejected: Path
    train: Path
    val: Path
    test: Path
    checkpoint: Path
    artifact_dir: Path
    eval_json: Path
    eval_md: Path
    bench_json: Path
    bench_md: Path
    summary: Path
    site_summary: Path


def make_paths(work_dir: Path, quant_type: str) -> PipelinePaths:
    work = work_dir.resolve()
    reports = work / "reports"
    return PipelinePaths(
        work_dir=work,
        raw=work / "raw.jsonl",
        clean=work / "clean.jsonl",
        rejected=work / "rejected.jsonl",
        train=work / "train.jsonl",
        val=work / "val.jsonl",
        test=work / "test.jsonl",
        checkpoint=work / "checkpoints" / "student",
        artifact_dir=work / "artifacts" / f"student-{quant_type}",
        eval_json=reports / "eval.json",
        eval_md=reports / "eval.md",
        bench_json=reports / "benchmark.json",
        bench_md=reports / "benchmark.md",
        summary=work / "pipeline_summary.json",
        site_summary=reports / "site_summary.json",
    )


def log_stage(number: int, title: str, detail: str) -> None:
    print(f"[{number}/{STAGES}] {title}: {detail}", flush=True)


def write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def copy_report_pair(
    json_source: Path, md_source: Path, directory: Path, prefix: str
) -> tuple[Path, Path]:
    """Copy a JSON/Markdown report pair under timestamped names."""
    json_target, md_target = em.timestamped_report_paths(directory, prefix)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(json_source, json_target)
    shutil.copy2(md_source, md_target)
    return json_target, md_target


def split_rows(rows: list[dict], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Deterministic 80/10/10 split with a fixed seed."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 10:
        raise ValueError("need at least 10 valid rows for an 80/10/10 split")
    n_train = int(len(shuffled) * 0.8)
    n_val = int(len(shuffled) * 0.1)
    return shuffled[:n_train], shuffled[n_train : n_train + n_val], shuffled[n_train + n_val :]


def mock_train_backend(plan: ts.TrainingPlan, train_rows: list[dict], val_rows: list[dict]) -> None:
    """Offline stand-in: writes a tiny checkpoint artifact for later stages."""
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    (plan.output_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "task_id": plan.task_id,
                "base_model": plan.base_model,
                "lora_r": plan.lora_r,
                "mock": True,
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (plan.output_dir / "model.bin").write_bytes(b"weightless-mock-student\x00" * 64)
    (plan.output_dir / "training_manifest.json").write_text(
        json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8"
    )


def build_site_summary(
    summary: dict,
    config,
    evaluation: em.EvalResult,
    results: list[bt.TierResult],
) -> dict:
    """Compact payload the static site can render, explicitly marked mock.

    Nothing here is a measured run: every entry carries measured=False so the
    site labels the figures instead of presenting them as benchmarks.
    """
    candidate_defaults = {
        "size_class": "unspecified",
        "quant": "f16",
        "artifact_bytes": None,
        "artifact_human": None,
        "format_valid_rate": None,
        "safety_compliance_rate": None,
        "p95_latency_ms": None,
        "mean_latency_ms": None,
        "tokens_per_second": None,
        "peak_rss_bytes": None,
        "peak_rss_human": None,
        "peak_rss_measured": False,
    }

    def candidate(name: str, role: str, metrics: em.Metrics) -> dict:
        return {
            **candidate_defaults,
            **metrics.to_dict(),
            "name": name,
            "role": role,
            "measured": False,
            "mock": True,
        }

    student = evaluation.student.to_dict()
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_pipeline.py",
        "kind": "pipeline-smoke",
        "status": "smoke",
        "mock": True,
        "measured": False,
        "task_id": config.task_id,
        "work_dir": summary["work_dir"],
        "note": (
            "Smoke run (mock): every stage ran with stub predictors. "
            "These figures are not model measurements."
        ),
        "stages": {
            key: summary.get(key)
            for key in ("generate", "filter", "split", "export", "benchmark")
        },
        "tiers": [
            {**result.to_dict(), "measured": False, "mock": True}
            for result in results
        ],
        "artifacts": [],
        "candidates": [
            candidate("baseline", "baseline", evaluation.baseline),
            candidate("student", "student", evaluation.student),
        ],
        "tasks": [
            {
                "task_id": config.task_id,
                "task_type": config.task_type,
                "total": evaluation.test_rows,
                "verifier_pass_rate": student["verifier_pass_rate"],
                "exact_match_rate": student["exact_match_rate"],
                "structural_match_rate": student["structural_match_rate"],
            }
        ],
    }


def run_pipeline(args: argparse.Namespace) -> dict:
    """Execute every stage in order and return a JSON-serializable summary."""
    problems = check_work_dir(args.work_dir, mock=args.mock)
    if problems:
        raise ValueError(
            "; ".join(problems) + " (heavy outputs belong on D:\\Weightless\\v0.1.0)"
        )
    paths = make_paths(args.work_dir, args.quant_type)
    if args.smoke and paths.work_dir.exists() and any(paths.work_dir.iterdir()):
        raise ValueError(
            f"smoke run needs a clean work dir; {paths.work_dir} is not empty"
        )
    paths.work_dir.mkdir(parents=True, exist_ok=True)
    config = load_task_config(args.task_config)
    teacher = load_teacher_config(args.teacher_config)
    seed = teacher.seed
    summary: dict = {
        "work_dir": str(paths.work_dir),
        "task_id": config.task_id,
        "seed": seed,
        "count_requested": args.count,
        "mock": args.mock,
        "smoke": args.smoke,
        "skip_train": args.skip_train,
    }

    # 1. Generate
    generation = gd.generate_dataset(
        config,
        out_path=paths.raw,
        count=args.count,
        seed=seed,
        endpoint=teacher.endpoint,
        model=teacher.model,
        mock=args.mock,
        checkpoint_every=teacher.checkpoint_every,
        num_ctx=teacher.num_ctx,
        temperature=teacher.temperature,
        top_p=teacher.top_p,
        top_k=teacher.top_k,
        presence_penalty=teacher.presence_penalty,
        max_tokens=teacher.max_tokens,
        timeout=teacher.timeout_sec,
        think_strip=teacher.think_strip,
        enable_thinking=teacher.enable_thinking,
        mock_response=task_mock_response(config) if args.mock else None,
    )
    log_stage(1, "generate", f"{paths.raw} ({generation.generated} rows)")
    summary["generate"] = generation.__dict__

    # 2. Filter
    filtering = filter_jsonl(
        paths.raw, RowValidator(config), out_path=paths.clean, rejected_path=paths.rejected
    )
    log_stage(
        2,
        "filter",
        f"{paths.clean} ({filtering.passed} passed), {paths.rejected} ({filtering.rejected} rejected)",
    )
    summary["filter"] = {
        "total": filtering.total,
        "passed": filtering.passed,
        "rejected": filtering.rejected,
    }
    if filtering.passed == 0:
        raise ValueError("no valid rows after filtering; cannot continue pipeline")

    rows = [
        json.loads(line)
        for line in paths.clean.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    train_rows, val_rows, test_rows = split_rows(rows, seed)
    write_jsonl(paths.train, train_rows)
    write_jsonl(paths.val, val_rows)
    write_jsonl(paths.test, test_rows)
    log_stage(
        3,
        "split",
        f"80/10/10 seed={seed}: {paths.train} ({len(train_rows)}), "
        f"{paths.val} ({len(val_rows)}), {paths.test} ({len(test_rows)})",
    )
    summary["split"] = {
        "train": len(train_rows),
        "val": len(val_rows),
        "test": len(test_rows),
    }

    # 4. Train
    plan = ts.TrainingPlan(
        base_model=args.base_model,
        output_dir=paths.checkpoint,
        epochs=ts.DEFAULT_EPOCHS,
        seed=seed,
        train_rows=len(train_rows),
        val_rows=len(val_rows),
        task_id=config.task_id,
    )
    if args.skip_train:
        mock_train_backend(plan, train_rows, val_rows)
        log_stage(4, "train", f"SKIPPED -- stub checkpoint at {paths.checkpoint}")
    elif args.mock:
        ts.run_training(plan, train_rows, val_rows, backend=mock_train_backend)
        log_stage(4, "train", f"mock student checkpoint at {paths.checkpoint}")
    else:
        ts.run_training(plan, train_rows, val_rows)
        log_stage(4, "train", f"fine-tuned adapter at {paths.checkpoint}")
    summary["checkpoint"] = str(paths.checkpoint)

    # 5. Evaluate
    if args.mock:
        baseline_predictor, _ = em.make_mock_predictors()
        student_predictor = task_mock_predictor(config)
    else:
        baseline_predictor = em.make_http_predictor(args.base_model, teacher.endpoint, seed)
        student_predictor = em.make_http_predictor(str(paths.checkpoint), teacher.endpoint, seed)
    evaluation = em.evaluate_rows(
        rows=test_rows,
        config=config,
        baseline_predictor=baseline_predictor,
        student_predictor=student_predictor,
        baseline_model=args.base_model,
        student_model=str(paths.checkpoint),
    )
    em.write_reports(evaluation, paths.eval_json, paths.eval_md, mock=args.mock)
    if args.report_dir is not None:
        copy_report_pair(paths.eval_json, paths.eval_md, args.report_dir, "eval")
    baseline_metrics = evaluation.baseline.to_dict()
    student_metrics = evaluation.student.to_dict()
    log_stage(
        5,
        "evaluate",
        f"{paths.eval_json}, {paths.eval_md} "
        f"(student exact={student_metrics['exact_match_rate']:.1%})",
    )
    summary["evaluation"] = {
        "baseline_exact_match_rate": baseline_metrics["exact_match_rate"],
        "student_exact_match_rate": student_metrics["exact_match_rate"],
        "student_verifier_pass_rate": student_metrics["verifier_pass_rate"],
    }

    # 6. Export / quantize
    manifest = eq.export_artifact(
        paths.checkpoint, paths.artifact_dir, args.quant_type, execute=False
    )
    log_stage(
        6,
        "export",
        f"{paths.artifact_dir} ({manifest['artifact_bytes_human']}, "
        f"quant={manifest['quantization_status']})",
    )
    summary["export"] = {
        "artifact_dir": str(paths.artifact_dir),
        "artifact_bytes": manifest["artifact_bytes"],
        "quantization_status": manifest["quantization_status"],
    }

    # 7. Benchmark
    if args.mock:
        predictor = task_mock_predictor(config)
        baseline = None
    else:
        predictor = em.make_http_predictor(str(paths.artifact_dir), teacher.endpoint, seed)
        baseline = em.make_http_predictor(args.base_model, teacher.endpoint, seed)
    targets = load_targets_config()
    artifact_bytes = bt.artifact_size(paths.artifact_dir)
    peak_rss = bt.current_peak_rss_bytes()
    results = [
        bt.benchmark_tier(
            name,
            tier,
            config,
            test_rows,
            predictor,
            artifact_bytes,
            peak_rss,
            baseline_predictor=baseline,
        )
        for name, tier in targets.tiers.items()
    ]
    bt.write_reports(
        results, paths.artifact_dir, paths.bench_json, paths.bench_md, mock=args.mock
    )
    if args.report_dir is not None:
        copy_report_pair(paths.bench_json, paths.bench_md, args.report_dir, "benchmark")
    log_stage(
        7,
        "benchmark",
        f"{paths.bench_json}, {paths.bench_md} "
        f"({sum(result.passed for result in results)}/{len(results)} tiers pass)",
    )
    summary["benchmark"] = {
        "all_tiers_pass": all(result.passed for result in results),
        "tiers": {result.tier: result.passed for result in results},
    }

    if args.smoke:
        site_summary = build_site_summary(summary, config, evaluation, results)
        paths.site_summary.parent.mkdir(parents=True, exist_ok=True)
        paths.site_summary.write_text(
            json.dumps(site_summary, indent=2) + "\n", encoding="utf-8"
        )
        summary["site_summary"] = str(paths.site_summary)
        if args.report_dir is not None:
            json_target, _ = em.timestamped_report_paths(args.report_dir, "site-summary")
            args.report_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(paths.site_summary, json_target)

    summary["report_dir"] = str(args.report_dir) if args.report_dir else None
    paths.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"pipeline complete: {paths.summary}")
    if args.smoke:
        print(f"site summary: {paths.site_summary}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full distillation pipeline.")
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG_PATH)
    parser.add_argument("--teacher-config", type=Path, default=DEFAULT_TEACHER_CONFIG_PATH)
    parser.add_argument("--count", type=int, default=20, help="number of generated rows")
    parser.add_argument("--base-model", default="local-base", help="base/baseline model name")
    parser.add_argument("--quant-type", default="q4_k_m", choices=sorted(eq.QUANT_COMMANDS))
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--report-dir",
        type=Path,
        help="also copy eval/benchmark reports here with timestamped names",
    )
    parser.add_argument("--mock", action="store_true", help="all stages offline and deterministic")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "quick mock end-to-end run into a clean dir, exporting a compact "
            "site summary (implies --mock)"
        ),
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="skip training and write a stub checkpoint so downstream stages still run",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.smoke:
        args.mock = True
        if args.work_dir == DEFAULT_WORK_DIR:
            args.work_dir = SMOKE_WORK_DIR
    if args.count < 10:
        parser.error("--count must be >= 10 for an 80/10/10 split")
    try:
        summary = run_pipeline(args)
    except (ValueError, FileNotFoundError, ts.TrainingBackendError, eq.ExportError) as exc:
        print(f"pipeline failed: {exc}", file=sys.stderr)
        return 1
    return 0 if summary["benchmark"]["all_tiers_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
