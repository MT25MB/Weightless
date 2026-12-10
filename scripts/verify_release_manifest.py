#!/usr/bin/env python3
"""Verify release manifests for the q4_k_m and q8_0 profiles.

Each manifest is validated for:

* identity metadata - schema version, generator, model id, teacher, base
  student and quantization format;
* metadata checksum integrity - every recorded file must have a 64-hex
  SHA-256, a positive byte size, and (when the files are reachable) reproduce;
* weight exclusion - .gguf/.safetensors and friends must appear under
  excluded_files, never hashed into the checksums.

Real runs build the manifests in-process from the artifact directory with
scripts/build_release_manifest.py (weights are excluded, only metadata is
hashed). --mock validates fixture manifests instead and needs no D: drive.
Generated reports are routed off C: by default.

Usage:
    python scripts/verify_release_manifest.py --dry-run
    python scripts/verify_release_manifest.py --mock
    python scripts/verify_release_manifest.py --variants q4_k_m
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

from scripts.audit_quant_manifest import audit_manifest
from scripts.build_release_manifest import build_manifest
from scripts.run_live_quant_build import drive_problems

VARIANTS = ("q4_k_m", "q8_0")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_ARTIFACT_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\release-manifest-verify")
REPORT_NAME = "verify-release-manifest.json"
REQUIRED_IDENTITY = ("model_id", "teacher_model", "base_student_model", "quantization_format")

FIXTURE_MANIFESTS: dict[str, dict] = {
    variant: {
        "schema_version": 1,
        "generated_by": "scripts/build_release_manifest.py",
        "model_id": f"weightless-mock-{variant}",
        "teacher_model": "qwen3.8:27b",
        "base_student_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "quantization_format": variant,
        "checksums": [{"path": "config.json", "sha256": "a" * 64, "bytes": 2}],
        "excluded_files": [{"path": f"student.{variant}.gguf", "reason": "GGUF weights"}],
        "weights": [],
    }
    for variant in VARIANTS
}


def identity_problems(manifest: dict) -> list[str]:
    problems = []
    if manifest.get("schema_version") != 1:
        problems.append(f"schema_version is {manifest.get('schema_version')!r}, not 1")
    if manifest.get("generated_by") != "scripts/build_release_manifest.py":
        problems.append(
            f"generated_by is {manifest.get('generated_by')!r}, not scripts/build_release_manifest.py"
        )
    for key in REQUIRED_IDENTITY:
        value = manifest.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"missing {key}")
    return problems


def verify_manifest(manifest: dict, root: Path | None, variant: str) -> dict:
    """Identity, checksums and weight exclusion for one manifest."""
    identity = identity_problems(manifest)
    if manifest.get("quantization_format") != variant:
        identity.append(
            f"quantization_format {manifest.get('quantization_format')!r} is not {variant}"
        )
    checks = audit_manifest(manifest, root)
    problems = identity + checks["problems"]
    return {
        "variant": variant,
        "model_id": manifest.get("model_id"),
        "checksums": checks["checksums"],
        "excluded_weights": checks["excluded_weights"],
        "weights_hashed": checks["weights_hashed"],
        "problems": problems,
        "ok": not problems,
    }


def resolve_variant_dir(artifact_dir: Path, variant: str) -> Path | None:
    """A per-variant export directory, never a broad parent by accident."""
    for candidate in (
        artifact_dir / "artifacts" / "student-multi-v6" / variant,
        artifact_dir / variant,
    ):
        if candidate.is_dir() and ((candidate / "manifest.json").is_file() or any(candidate.iterdir())):
            return candidate
    if (artifact_dir / "manifest.json").is_file():
        return artifact_dir
    return None


def collect(artifact_dir: Path, variants: list[str], *, mock: bool) -> dict:
    """A manifest (and its verification) per requested variant."""
    results = {}
    for variant in variants:
        if mock:
            results[variant] = verify_manifest(FIXTURE_MANIFESTS[variant], None, variant)
            results[variant]["source"] = "mock fixture"
            continue
        directory = resolve_variant_dir(artifact_dir, variant)
        if directory is None:
            results[variant] = {
                "variant": variant,
                "ok": False,
                "problems": [f"no manifest-bearing artifact directory for {variant} under {artifact_dir}"],
                "checksums": 0,
                "excluded_weights": 0,
                "weights_hashed": 0,
            }
            continue
        try:
            manifest = build_manifest(
                directory,
                task_configs=sorted(TASKS_DIR.glob("*.yaml")),
                benchmark_dir=REPO_ROOT / "artifacts" / "benchmarks",
            )
        except (OSError, ValueError) as exc:
            results[variant] = {
                "variant": variant, "ok": False, "problems": [str(exc)],
                "checksums": 0, "excluded_weights": 0, "weights_hashed": 0,
            }
            continue
        results[variant] = verify_manifest(manifest, directory, variant)
        results[variant]["source"] = str(directory)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify release manifests for the q4_k_m and q8_0 profiles."
    )
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    unknown = [item for item in variants if item not in VARIANTS]
    if unknown:
        parser.error(f"unknown variant: {unknown}")
    report_dir_problems = drive_problems(args.output_dir)
    if report_dir_problems and not args.mock:
        parser.error(f"output dir must not be on C: ({report_dir_problems[0]})")

    if args.dry_run:
        print("[dry-run] no files written")
        print(f"variants: {variants}")
        print(f"artifact dir: {args.artifact_dir}")
        print(f"report dir: {args.output_dir}")
        return 0

    results = collect(args.artifact_dir, variants, mock=args.mock)
    report = {
        "schema_version": 1,
        "generated_by": "scripts/verify_release_manifest.py",
        "mock": args.mock,
        "artifact_dir": str(args.artifact_dir),
        "variants": results,
        "summary": {
            "variants": len(results),
            "ok": sum(1 for entry in results.values() if entry["ok"]),
            "problems": sum(len(entry["problems"]) for entry in results.values()),
        },
    }
    for variant, entry in results.items():
        print(
            f"{variant:<7} ok={entry['ok']} checksums={entry['checksums']} "
            f"excluded_weights={entry['excluded_weights']} weights_hashed={entry['weights_hashed']} "
            f"({entry.get('source')})"
        )
        for problem in entry["problems"]:
            print(f"PROBLEM {variant}: {problem}")
    summary = report["summary"]
    print(
        f"release manifest: {summary['ok']}/{summary['variants']} variant(s) verified, "
        f"{summary['problems']} problem(s)"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] == summary["variants"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
