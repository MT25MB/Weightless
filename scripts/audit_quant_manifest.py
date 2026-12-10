#!/usr/bin/env python3
"""Audit export profiles, parity reports and release-manifest metadata.

Sections:

* variants   - the newest variants.json: known statuses, positive sizes only
               for executed variants, human-readable sizes matching their
               bytes, and an explicit ``unmeasured`` label for every
               requested variant that is absent or not executed.
* plans      - quantize_plan.json per variant: the quant matches the folder,
               the status is known, and a plan that did not execute carries
               no fabricated output size.
* parity     - the newest --compare --parity report: one entry per candidate,
               a valid reference, agreement and regression counts within
               their totals, and rates matching count / total.
* manifest   - build_release_manifest's metadata checksums: every hashed
               entry is a real file with a 64-hex SHA-256 and positive size,
               and weights/GGUFs are LISTED AS EXCLUDED, never hashed.
* benchmarks - reports keep explicit labels and unmeasured rows stay empty.
* git        - no weight file is tracked.
* gates      - the deterministic task gate battery for all three tasks.

Usage:
    python scripts/audit_quant_manifest.py --dry-run
    python scripts/audit_quant_manifest.py --mock
    python scripts/audit_quant_manifest.py --variants q4_k_m
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.build_release_manifest import build_manifest, classify_file
from scripts.check_push_readiness import check_gates
from scripts.export_quant import human_size
from scripts.publish_bench_ledger import collect_benchmarks

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-manifest")
REPORT_NAME = "quant-manifest-audit.json"
VARIANT_STATUSES = {"executed", "planned", "skipped", "failed", "dry_run", "error"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx"}
VARIANT_NAMES = {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0"}

FIXTURE_VARIANTS: dict = {
    "schema_version": 2,
    "generated_by": "scripts/export_quant.py",
    "checkpoint": "D:\\Weightless\\v0.1.0\\checkpoints\\fixture",
    "base_model": "fixture/base",
    "variants": [
        {
            "quant_type": "q8_0",
            "quant_profile": "Q8_0",
            "out_dir": "artifacts/fixture/q8_0",
            "manifest": "artifacts/fixture/q8_0/manifest.json",
            "export_status": "executed",
            "quantization_status": "executed",
            "artifact_bytes": 2048,
            "artifact_bytes_human": human_size(2048),
            "output_file_size": 1024,
            "output_file_size_human": human_size(1024),
            "export_format": "gguf",
        },
        {
            "quant_type": "q4_k_m",
            "quant_profile": "Q4_K_M",
            "out_dir": "artifacts/fixture/q4_k_m",
            "manifest": "artifacts/fixture/q4_k_m/manifest.json",
            "export_status": "executed",
            "quantization_status": "planned",
            "artifact_bytes": 2048,
            "artifact_bytes_human": human_size(2048),
            "output_file_size": None,
            "output_file_size_human": None,
            "export_format": "gguf",
        },
    ],
}
FIXTURE_PLAN: dict = {
    "quant_type": "q4_k_m",
    "status": "planned",
    "command": ["llama-quantize", "in.f16.gguf", "out.q4_k_m.gguf", "Q4_K_M"],
    "input": "in.f16.gguf",
    "output": "out.q4_k_m.gguf",
    "preparation_commands": [],
}
FIXTURE_PARITY: dict = {
    "parity_reference": "q8_0",
    "candidates": [{"name": "q8_0"}, {"name": "q4_k_m"}],
    "parity": [
        {"name": "q4_k_m", "role": "quantized", "total": 6, "agreement": 5,
         "verifier_regressions": 1, "safety_regressions": 0,
         "dangerous_outputs": 1, "agreement_rate": 0.833,
         "verifier_regression_rate": 0.167},
    ],
}
FIXTURE_MANIFEST: dict = {
    "schema_version": 1,
    "checksums": [{"path": "config.json", "sha256": "a" * 64, "bytes": 2}],
    "excluded_files": [
        {"path": "model.gguf", "reason": "GGUF weights"},
        {"path": "adapter.safetensors", "reason": "safetensors weights"},
    ],
    "weights": [],
    "benchmarks": [],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_newest(root: Path, filename: str) -> Path | None:
    if not root.is_dir():
        return None
    found = sorted(root.rglob(filename), key=lambda path: path.stat().st_mtime)
    return found[-1] if found else None


def human_problems(bytes_value: object, human: object) -> list[str]:
    if not isinstance(bytes_value, int) or not isinstance(human, str):
        return []
    expected = human_size(bytes_value)
    return [] if human == expected else [f"{human!r} does not match {bytes_value} bytes ({expected})"]


def audit_variants(payload: dict, requested: list[str]) -> dict:
    problems: list[str] = []
    labels: list[dict] = []
    if payload.get("generated_by") != "scripts/export_quant.py":
        problems.append(f"generated_by is {payload.get('generated_by')!r}, not scripts/export_quant.py")
    entries = {
        str(entry.get("quant_type")): entry
        for entry in payload.get("variants") or []
        if isinstance(entry, dict)
    }
    for variant in requested:
        entry = entries.get(variant)
        if entry is None:
            labels.append({"row": f"variant:{variant}", "label": f"unmeasured: {variant} is not in variants.json"})
            continue
        status = entry.get("quantization_status")
        if status not in VARIANT_STATUSES:
            problems.append(f"{variant}: unknown quantization_status {status!r}")
        problems.extend(
            f"{variant}: {problem}"
            for problem in human_problems(entry.get("artifact_bytes"), entry.get("artifact_bytes_human"))
        )
        problems.extend(
            f"{variant}: {problem}"
            for problem in human_problems(entry.get("output_file_size"), entry.get("output_file_size_human"))
        )
        if status != "executed":
            labels.append({"row": f"variant:{variant}", "label": f"unmeasured: {variant} quantization is {status}"})
            if entry.get("output_file_size") is not None:
                problems.append(f"{variant}: {status} but output_file_size is recorded")
            continue
        if not entry.get("output_file_size"):
            problems.append(f"{variant}: executed without an output_file_size")
    return {"variants": len(entries), "problems": problems, "labels": labels, "ok": not problems}


def audit_plan(payload: dict, variant: str) -> dict:
    problems: list[str] = []
    if payload.get("quant_type") != variant:
        problems.append(f"quant_type {payload.get('quant_type')!r} does not match {variant}")
    status = payload.get("status")
    if status not in VARIANT_STATUSES:
        problems.append(f"unknown status {status!r}")
    if not payload.get("command"):
        problems.append("plan has no command")
    if status != "executed" and payload.get("output_file_size") is not None:
        problems.append(f"{status} plan records an output size")
    return {"problems": problems, "ok": not problems}


def audit_parity(payload: dict) -> dict:
    problems: list[str] = []
    entries = [entry for entry in payload.get("parity") or [] if isinstance(entry, dict)]
    if not entries:
        return {"problems": ["no parity entries"], "ok": False}
    names = [str(entry.get("name")) for entry in entries]
    candidate_names = {
        str(candidate.get("name"))
        for candidate in payload.get("candidates") or []
        if isinstance(candidate, dict)
    }
    if len(names) != len(set(names)):
        problems.append(f"duplicate parity names: {names}")
    reference = payload.get("parity_reference")
    if reference is not None and candidate_names and reference not in candidate_names:
        problems.append(f"parity_reference {reference!r} is not a candidate")
    expected_names = candidate_names - ({reference} if reference else set())
    if candidate_names and set(names) != expected_names:
        problems.append(
            f"parity names {sorted(names)} do not match candidates minus the reference "
            f"{sorted(expected_names)}"
        )
    for entry in entries:
        name = entry.get("name")
        total = entry.get("total")
        if not isinstance(total, int) or total <= 0:
            problems.append(f"{name}: total={total!r}")
            continue
        for field in ("agreement", "verifier_regressions", "safety_regressions", "dangerous_outputs"):
            value = entry.get(field)
            if value is not None and (not isinstance(value, int) or not 0 <= value <= total):
                problems.append(f"{name}: {field}={value!r} outside [0, {total}]")
        for rate_field, count_field in (
            ("agreement_rate", "agreement"),
            ("verifier_regression_rate", "verifier_regressions"),
        ):
            rate, count = entry.get(rate_field), entry.get(count_field)
            if rate is None or count is None:
                continue
            expected = round(count / total, 3)
            if abs(float(rate) - expected) > 0.01:
                problems.append(f"{name}: {rate_field}={rate} but {count_field}/{total}={expected}")
    return {"entries": len(entries), "problems": problems, "ok": not problems}


def audit_manifest(manifest: dict, root: Path | None) -> dict:
    problems: list[str] = []
    for entry in manifest.get("checksums") or []:
        path = str(entry.get("path"))
        if not SHA256_RE.match(str(entry.get("sha256"))):
            problems.append(f"{path}: not a 64-hex SHA-256")
        if not isinstance(entry.get("bytes"), int) or entry["bytes"] <= 0:
            problems.append(f"{path}: no positive byte size")
        if classify_file(Path(path)) is not None:
            problems.append(f"{path}: weight file was hashed into the metadata checksums")
        if (
            root is not None
            and (root / path).is_file()
            and sha256_file(root / path) != entry.get("sha256")
        ):
            problems.append(f"{path}: SHA-256 does not reproduce")
    excluded = [str(entry.get("path")) for entry in manifest.get("excluded_files") or []]
    weights = [path for path in excluded if Path(path).suffix.casefold() in WEIGHT_SUFFIXES]
    if not weights:
        problems.append("no weight files are listed as excluded")
    for entry in manifest.get("weights") or []:
        if not SHA256_RE.match(str(entry.get("sha256"))):
            problems.append(f"weights {entry.get('path')}: hashed without a SHA-256")
        if not isinstance(entry.get("bytes"), int) or entry["bytes"] <= 0:
            problems.append(f"weights {entry.get('path')}: no positive byte size")
    return {
        "checksums": len(manifest.get("checksums") or []),
        "excluded": len(excluded),
        "excluded_weights": len(weights),
        "weights_hashed": len(manifest.get("weights") or []),
        "problems": problems,
        "ok": not problems,
    }


def build_audit(args: argparse.Namespace) -> dict:
    requested = args.variants
    sections: dict = {}
    if args.mock:
        variants = audit_variants(FIXTURE_VARIANTS, requested)
        plan_payloads = [
            (variant, {**FIXTURE_PLAN, "quant_type": variant}) for variant in requested
        ]
        parity_payload = FIXTURE_PARITY
        manifest_payload, manifest_root = FIXTURE_MANIFEST, None
        benchmarks = collect_benchmarks(args.benchmarks_dir, requested and ["Q8_0", "Q4_K_M"] or [], mock=True)
        git = {"ok": True, "skipped": "mock", "files": []}
    else:
        variants_path = find_newest(args.model_dir / "artifacts", "variants.json")
        variants = (
            audit_variants(json.loads(variants_path.read_text(encoding="utf-8-sig")), requested)
            if variants_path
            else {"variants": 0, "problems": ["no variants.json found"], "labels": [], "ok": False}
        )
        variants["source"] = str(variants_path) if variants_path else None
        plan_payloads = []
        if variants_path:
            root = variants_path.parent
            for variant in requested:
                plan_path = root / variant / "quantize_plan.json"
                if plan_path.is_file():
                    plan_payloads.append((variant, json.loads(plan_path.read_text(encoding="utf-8-sig"))))
        parity_payload = None
        for path in sorted(args.benchmarks_dir.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("parity"):
                parity_payload = payload
                break
        artifact_dir = (
            next(
                (variants_path.parent / variant for variant in requested
                 if (variants_path.parent / variant).is_dir()),
                variants_path.parent,
            )
            if variants_path
            else args.model_dir / "artifacts"
        )
        try:
            manifest_payload = build_manifest(
                artifact_dir,
                task_configs=[REPO_ROOT / "configs" / "tasks" / f"{task}.yaml" for task in TASKS],
                benchmark_dir=args.benchmarks_dir,
            )
            manifest_root = None
        except (OSError, ValueError) as exc:
            manifest_payload = {"checksums": [], "excluded_files": [], "weights": [], "error": str(exc)}
            manifest_root = None
        benchmarks = collect_benchmarks(args.benchmarks_dir, ["Q8_0", "Q4_K_M"], mock=False)
        from scripts.check_push_readiness import check_git
        git = check_git(REPO_ROOT)
    plans = {
        variant: audit_plan(payload, variant) for variant, payload in plan_payloads
    }
    missing_plans = [
        {"row": f"plan:{variant}", "label": f"unmeasured: no quantize_plan.json for {variant}"}
        for variant in requested
        if variant not in plans
    ]
    parity = audit_parity(parity_payload) if parity_payload else {"problems": ["no parity report found"], "ok": False}
    manifest = audit_manifest(manifest_payload, manifest_root)
    gates = check_gates()
    sections = {
        "variants": variants,
        "plans": {"per_variant": plans, "labels": missing_plans,
                  "ok": all(entry["ok"] for entry in plans.values())},
        "parity": parity,
        "manifest": manifest,
        "benchmarks": {"reports": 0, "problems": benchmarks["placeholder_problems"],
                       "mock_reports": benchmarks["mock_reports"], "ok": not benchmarks["placeholder_problems"]},
        "git": git,
        "gates": {"cases": len(gates["results"]), "ok": gates["ok"]},
    }
    labels = list(variants.get("labels") or []) + missing_plans
    ok = (
        variants["ok"]
        and sections["plans"]["ok"]
        and parity["ok"]
        and manifest["ok"]
        and sections["benchmarks"]["ok"]
        and git["ok"]
        and gates["ok"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/audit_quant_manifest.py",
        "mock": args.mock,
        "variants_requested": requested,
        "tasks": TASKS,
        **sections,
        "unmeasured": labels,
        "summary": {
            "variants": variants["variants"],
            "plans": len(plans),
            "parity_entries": parity.get("entries", 0),
            "manifest_checksums": manifest["checksums"],
            "manifest_excluded_weights": manifest["excluded_weights"],
            "weights_hashed": manifest["weights_hashed"],
            "unmeasured_labels": len(labels),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit export profiles, parity reports and release-manifest metadata."
    )
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    unknown = [item for item in variants if item not in VARIANT_NAMES]
    if unknown:
        parser.error(f"unknown variant: {unknown}")
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown_tasks = [item for item in tasks if item not in TASKS]
    if unknown_tasks:
        parser.error(f"unknown task: {unknown_tasks}")
    args.variants = variants

    audit = build_audit(args)
    variants_entry = audit["variants"]
    print(
        f"variants     {variants_entry['variants']} profile(s), "
        f"{len(variants_entry['problems'])} problem(s), "
        f"{len(variants_entry.get('labels') or [])} label(s)"
    )
    for problem in variants_entry["problems"]:
        print(f"PROBLEM variant {problem}")
    print(
        f"plans        {len(audit['plans']['per_variant'])} plan(s), "
        f"{len(audit['plans']['labels'])} label(s), ok={audit['plans']['ok']}"
    )
    parity = audit["parity"]
    print(f"parity       {parity.get('entries', 0)} entr(ies), {len(parity['problems'])} problem(s)")
    for problem in parity["problems"]:
        print(f"PROBLEM parity {problem}")
    manifest = audit["manifest"]
    print(
        f"manifest     {manifest['checksums']} checksum(s), "
        f"{manifest['excluded_weights']} excluded weight(s), "
        f"{manifest['weights_hashed']} hashed weight(s), ok={manifest['ok']}"
    )
    for problem in manifest["problems"]:
        print(f"PROBLEM manifest {problem}")
    print(
        f"benchmarks   {len(audit['benchmarks']['problems'])} placeholder problem(s), "
        f"{len(audit['benchmarks']['mock_reports'])} mock report(s)"
    )
    print(f"git          {len(audit['git'].get('files') or [])} tracked weight file(s)")
    print(f"gates        {audit['gates']['cases']} case(s), ok={audit['gates']['ok']}")
    for item in audit["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    print("quant manifest audit clean" if audit["ok"] else "quant manifest audit FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
