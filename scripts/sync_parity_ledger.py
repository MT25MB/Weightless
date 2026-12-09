#!/usr/bin/env python3
"""Reconcile verified artifacts with measured benchmarks in one ledger.

For every task/quant pair the ledger records:

* the local GGUF (path, size, SHA-256) or an explicit ``unmeasured`` label
  when it cannot be resolved;
* the measured (non-mock) benchmark entries that name the same quant, never
  invented when none exist;
* a parity status: ``parity`` (artifact and benchmark), ``artifact_only``,
  ``benchmark_only`` or ``missing_both``.

The deterministic gate self-check and the benchmark label/placeholder audit
are embedded in the same ledger, so a single JSON proves the gates still hold
(including think-block stripping) and no unmeasured row carries numbers.

Usage:
    python scripts/sync_parity_ledger.py --dry-run
    python scripts/sync_parity_ledger.py
    python scripts/sync_parity_ledger.py --model-dir D:\\Weightless\\v0.1.0 --output-dir reports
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

from scripts.build_release_manifest import benchmark_quant
from scripts.check_push_readiness import (
    check_benchmarks,
    check_gates,
    sha256_file,
)
from weightless.router import QUANTS, WeightlessRouter

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = DEFAULT_MODEL_DIR / "reports" / "parity-ledger"
LEDGER_NAME = "parity-ledger.json"
CANONICAL_QUANT = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}


def collect_artifacts(model_dir: Path) -> dict:
    """Verified GGUF metadata per task/quant, or an explicit unmeasured label."""
    router = WeightlessRouter(home=model_dir)
    artifacts: dict[tuple[str, str], dict] = {}
    hashes: dict[Path, str] = {}
    for task in TASKS:
        for quant in QUANTS:
            try:
                path = router.model_path(task, quant)
            except (FileNotFoundError, ValueError) as exc:
                artifacts[(task, quant)] = {
                    "status": "missing",
                    "label": f"unmeasured: {exc}",
                }
                continue
            size = path.stat().st_size
            if not size:
                artifacts[(task, quant)] = {
                    "status": "missing",
                    "label": f"unmeasured: empty artifact {path}",
                }
                continue
            artifacts[(task, quant)] = {
                "status": "verified",
                "path": str(path),
                "bytes": size,
                "sha256": hashes.setdefault(path, sha256_file(path)),
            }
    return artifacts


def collect_benchmarks(benchmarks_dir: Path) -> dict[str, list[dict]]:
    """Measured (non-mock) benchmark entries keyed by canonical quant name."""
    entries: dict[str, list[dict]] = {}
    if not benchmarks_dir.is_dir():
        return entries
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(payload, dict)
            and payload.get("tiers")
            and payload.get("mock") is False
        ):
            continue
        label = benchmark_quant(str(payload.get("model_path", "")))
        if label is None:
            continue
        quant = CANONICAL_QUANT.get(label, label)
        tier = payload["tiers"][0]
        entries.setdefault(quant, []).append(
            {
                "report": path.as_posix(),
                "model_path": payload.get("model_path"),
                "tier": tier.get("tier"),
                "p95_latency_ms": tier.get("p95_latency_ms"),
                "tokens_per_second": tier.get("tokens_per_second"),
                "peak_rss_bytes": tier.get("peak_rss_bytes"),
            }
        )
    return entries


def parity_status(artifact: dict, measured: list[dict]) -> str:
    if artifact["status"] == "verified":
        return "parity" if measured else "artifact_only"
    return "benchmark_only" if measured else "missing_both"


def unmeasured_label(status: str, quant: str, task: str) -> str | None:
    if status == "parity":
        return None
    if status == "artifact_only":
        return f"unmeasured: no benchmark entry for {quant}"
    if status == "benchmark_only":
        return f"unmeasured: no verified {quant} artifact for {task}"
    return f"unmeasured: no verified {quant} artifact and no benchmark entry for {task}"


def build_ledger(model_dir: Path, benchmarks_dir: Path) -> dict:
    """The full ledger: artifacts, benchmarks, parity rows, gates and labels."""
    artifacts = collect_artifacts(model_dir)
    benchmarks = collect_benchmarks(benchmarks_dir)
    entries = []
    for task in TASKS:
        for quant in QUANTS:
            artifact = artifacts[(task, quant)]
            measured = benchmarks.get(quant, [])
            status = parity_status(artifact, measured)
            entries.append(
                {
                    "task": task,
                    "quant": quant,
                    "artifact": artifact,
                    "benchmarks": measured,
                    "status": status,
                    "label": unmeasured_label(status, quant, task),
                }
            )
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    gates = check_gates()
    labels = check_benchmarks(benchmarks_dir)
    return {
        "schema_version": 1,
        "generated_by": "scripts/sync_parity_ledger.py",
        "model_dir": str(model_dir),
        "benchmarks_dir": str(benchmarks_dir),
        "gates": {"ok": gates["ok"], "cases": len(gates["results"])},
        "benchmark_labels": {
            "ok": labels["ok"],
            "reports": labels["reports"],
            "problems": labels["problems"],
            "warnings": labels["warnings"],
        },
        "summary": {
            "rows": len(entries),
            **{status: counts.get(status, 0) for status in (
                "parity", "artifact_only", "benchmark_only", "missing_both"
            )},
            "unmeasured": sum(1 for entry in entries if entry["label"]),
        },
        "entries": entries,
    }


def write_ledger(ledger: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / LEDGER_NAME
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconcile verified artifacts with measured benchmarks."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ledger = build_ledger(args.model_dir, args.benchmarks_dir)
    for entry in ledger["entries"]:
        artifact = entry["artifact"]
        artifact_text = (
            f"{artifact['bytes']} B sha256={artifact['sha256'][:12]}"
            if artifact["status"] == "verified"
            else artifact["label"]
        )
        benchmark_text = (
            f"{len(entry['benchmarks'])} benchmark(s)"
            if entry["benchmarks"]
            else entry["label"]
        )
        print(
            f"{entry['quant']:<7} {entry['task']:<15} {entry['status']:<14} "
            f"artifact=[{artifact_text}] benchmark=[{benchmark_text}]"
        )
    summary = ledger["summary"]
    print(
        f"ledger: {summary['rows']} rows, {summary['parity']} parity, "
        f"{summary['unmeasured']} unmeasured; gates ok={ledger['gates']['ok']}, "
        f"benchmark labels ok={ledger['benchmark_labels']['ok']}"
    )
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    path = write_ledger(ledger, args.output_dir)
    print(f"ledger: {path}")
    return 0 if ledger["gates"]["ok"] and ledger["benchmark_labels"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
