#!/usr/bin/env python3
"""Release artifact and honesty gate.

Three sections, one PASS/FAIL each:

* artifacts  - every requested Q8_0/Q4_K_M GGUF resolves under the model dir,
               is non-empty, has a SHA-256 (checked against the newest release
               manifest when it records one) and is a real GGUF: the file
               magic is ``GGUF`` with a positive format version. Missing or
               broken files carry an explicit ``unmeasured`` label.
* gates      - the deterministic gatekeepers for the requested tasks after
               think stripping: mkdir allow-list, safe CLI, strict JSON,
               valid regex.
* benchmarks - benchmark reports and the site payload keep explicit
               mock/measured labels, and unmeasured baseline/candidate/
               hardware-tier rows never carry fabricated numbers.

Usage:
    python scripts/gate_release_artifacts.py --dry-run
    python scripts/gate_release_artifacts.py --mock
    python scripts/gate_release_artifacts.py --quants Q4_K_M --tasks cli_helper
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

from scripts.verify_release_parity import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_SITE_DATA,
    TASKS,
    check_benchmarks,
    check_gates,
)
from scripts.verify_release_parity import (
    check_artifacts as verify_artifacts,
)
from weightless.router import QUANTS

GGUF_MAGIC = b"GGUF"
# The magic is 4 bytes, then a little-endian uint32 format version.
GGUF_HEADER_BYTES = 8


def read_gguf_header(path: Path) -> dict:
    """Magic and version of a GGUF file; raises when it is not one."""
    with path.open("rb") as handle:
        header = handle.read(GGUF_HEADER_BYTES)
    if len(header) < GGUF_HEADER_BYTES or header[:4] != GGUF_MAGIC:
        raise ValueError("not a GGUF file (bad magic)")
    version = int.from_bytes(header[4:8], "little")
    if version < 1:
        raise ValueError(f"unsupported GGUF version {version}")
    return {"magic": GGUF_MAGIC.decode(), "version": version}


def newest_manifest(model_dir: Path) -> Path | None:
    release = model_dir / "release"
    manifests = sorted(release.glob("quant-manifest-*.json")) if release.is_dir() else []
    return manifests[-1] if manifests else None


def check_release_artifacts(
    model_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    """Path/checksum verification plus a GGUF header check per artifact."""
    base = verify_artifacts(model_dir, quants, tasks, mock=mock)
    problems = list(base["problems"])
    headers: dict[str, dict] = {}
    if not mock:
        for key, entry in base["artifacts"].items():
            if entry["status"] != "verified":
                continue
            try:
                headers[key] = read_gguf_header(Path(entry["path"]))
            except (OSError, ValueError) as exc:
                problems.append(f"{key}: {exc}")
    manifest = newest_manifest(model_dir)
    checked = 0
    if manifest is not None and not mock:
        recorded = (
            json.loads(manifest.read_text(encoding="utf-8-sig")) or {}
        ).get("artifacts") or {}
        for key, entry in base["artifacts"].items():
            expected = (recorded.get(key) or {}).get("sha256")
            if expected is None:
                continue
            checked += 1
            if expected != entry.get("sha256"):
                problems.append(f"{key}: sha256 mismatch against {manifest.name}")
    return {
        "ok": not problems,
        "mock": base["mock"],
        "artifacts": base["artifacts"],
        "headers": headers,
        "manifest": str(manifest) if manifest else None,
        "manifest_checked": checked,
        "problems": problems,
    }


def run_gate(args: argparse.Namespace) -> dict:
    checks = {
        "artifacts": check_release_artifacts(
            args.model_dir, args.quants, args.tasks, mock=args.mock
        ),
        "gates": check_gates(args.tasks),
        "benchmarks": check_benchmarks(args.benchmarks_dir, args.site_data, mock=args.mock),
    }
    return {"checks": checks, "ok": all(entry["ok"] for entry in checks.values())}


def describe_plan(args: argparse.Namespace) -> list[str]:
    return [
        f"artifacts: {','.join(args.quants)} for {','.join(args.tasks)} under "
        f"{args.model_dir} - size, SHA-256, manifest and GGUF magic/version"
        + (" [mock]" if args.mock else ""),
        f"gates: deterministic gate self-check for {','.join(args.tasks)}",
        f"benchmarks: label and placeholder honesty in {args.benchmarks_dir} "
        f"and {args.site_data}" + (" [mock]" if args.mock else ""),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gate release artifacts for integrity and benchmark honesty."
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

    summary = run_gate(args)
    for name, entry in summary["checks"].items():
        marker = "PASS" if entry["ok"] else "FAIL"
        if name == "artifacts":
            verified = sum(
                1 for item in entry["artifacts"].values() if item["status"] == "verified"
            )
            versions = sorted({header["version"] for header in entry["headers"].values()})
            detail = (
                f"{verified}/{len(entry['artifacts'])} verified"
                + (f", GGUF version(s) {versions}" if versions else "")
                + (" [mock]" if entry["mock"] else "")
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        elif name == "gates":
            passed = sum(1 for row in entry["results"] if row["ok"])
            detail = f"{passed}/{entry['cases']} cases behave"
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
    print("release artifacts verified" if summary["ok"] else "release artifacts FAILED")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
