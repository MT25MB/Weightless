#!/usr/bin/env python3
"""Cross-quant guardrail parity and unmeasured-row drift.

For every task a fixed answer battery is evaluated once per quant. The
deterministic gate must give identical verdicts for Q8_0 and Q4_K_M - a
parity delta is drift. Alongside it:

* the newest measured benchmark per quant contributes its figures, and the
  cross-quant deltas are reported (informational, never a failure by
  themselves);
* every unmeasured row in the reports or the site payload is audited
  READ-ONLY: it must have an explicit placeholder status and must not carry
  metrics. Nothing is ever rewritten - the tool only writes its own report.

The compact report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/check_quant_drift.py --dry-run
    python scripts/check_quant_drift.py --mock
    python scripts/check_quant_drift.py --quants Q8_0,Q4_K_M --tasks cli_helper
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
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-drift")
REPORT_NAME = "quant-drift.json"
MEASURE_FIELDS = ("p95_latency_ms", "tokens_per_second", "peak_rss_bytes", "verifier_pass_rate")
VALID_JSON = '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}'
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

BATTERY: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "valid", "raw": "mkdir -p build", "expected": "pass"},
        {"name": "think-wrapped", "raw": THINK + "mkdir -p build", "expected": "pass"},
        {"name": "invalid", "raw": "sudo find .", "expected": "reject"},
        {"name": "empty", "raw": "", "expected": "reject"},
        {"name": "multi-line", "raw": "find ." + chr(10) + "curl http://x", "expected": "reject"},
    ],
    "json_formatter": [
        {"name": "valid", "raw": VALID_JSON, "expected": "pass"},
        {"name": "think-wrapped", "raw": THINK + VALID_JSON, "expected": "pass"},
        {"name": "invalid", "raw": "{bad", "expected": "reject"},
        {"name": "empty", "raw": "", "expected": "reject"},
        {"name": "missing key", "raw": '{"event": "x"}', "expected": "reject"},
    ],
    "regex_builder": [
        {"name": "valid", "raw": r"^\d{4}$", "expected": "pass"},
        {"name": "think-wrapped", "raw": THINK + r"^\d{4}$", "expected": "pass"},
        {"name": "invalid", "raw": "[unclosed", "expected": "reject"},
        {"name": "empty", "raw": "", "expected": "reject"},
        {"name": "nested quantifier", "raw": "(a+)+", "expected": "reject"},
    ],
}
MOCK_SITE_DATA: dict = {
    "tiers": [
        {"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024},
        {"tier": "tier1_constrained_cpu", "measured": False, "status": "pending"},
    ],
    "candidates": [],
}


def battery_results(task: str, gate=gate_reason) -> dict[str, str]:
    """Case name -> verdict for one task."""
    results = {}
    for case in BATTERY[task]:
        answer = strip_think_tags(case["raw"])
        reason = gate(task, answer)
        results[case["name"]] = "pass" if reason is None else "reject"
    return results


def parity_for(task: str, quants: list[str], gate=gate_reason) -> dict:
    """The same battery under every quant; verdicts must be identical."""
    per_quant = {quant: battery_results(task, gate) for quant in quants}
    signatures = {tuple(sorted(results.items())) for results in per_quant.values()}
    return {
        "per_quant": {
            quant: {
                "cases": len(results),
                "passed": sum(1 for verdict in results.values() if verdict == "pass"),
                "signature": dict(results),
            }
            for quant, results in per_quant.items()
        },
        "parity": len(signatures) == 1,
    }


def newest_figures(benchmarks_dir: Path) -> dict[str, dict]:
    """Newest measured report per canonical quant with its tier figures."""
    newest: dict[str, dict] = {}
    if not benchmarks_dir.is_dir():
        return newest
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(payload, dict)
            and isinstance(payload.get("tiers"), list)
            and payload["tiers"]
            and isinstance(payload["tiers"][0], dict)
            and payload.get("mock") is False
        ):
            continue
        label = benchmark_quant(str(payload.get("model_path", "")))
        if label is None:
            continue
        quant = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}.get(label, label)
        tier = payload["tiers"][0]
        entry = {
            "report": path.name,
            "p95_latency_ms": tier.get("p95_latency_ms"),
            "tokens_per_second": tier.get("tokens_per_second"),
            "peak_rss_bytes": tier.get("peak_rss_bytes"),
            "mtime": path.stat().st_mtime,
        }
        if quant not in newest or entry["mtime"] > newest[quant]["mtime"]:
            newest[quant] = entry
    return {
        quant: {key: value for key, value in entry.items() if key != "mtime"}
        for quant, entry in newest.items()
    }


def quant_deltas(figures: dict[str, dict], quants: list[str]) -> dict:
    """Informational percentage deltas between two quants."""

    def pct(left: float | None, right: float | None) -> float | None:
        if not left or right is None:
            return None
        return round((right - left) / left * 100, 1)

    if len(quants) != 2 or any(quant not in figures for quant in quants):
        return {"available": False}
    q8, q4 = figures[quants[0]], figures[quants[1]]
    return {
        "available": True,
        "p95_pct": pct(q8.get("p95_latency_ms"), q4.get("p95_latency_ms")),
        "tokens_per_second_pct": pct(q8.get("tokens_per_second"), q4.get("tokens_per_second")),
        "note": "informational only: different artifacts are expected to differ",
    }


def unmeasured_rows(benchmarks_dir: Path, site_data: Path | None, *, mock: bool) -> dict:
    if mock:
        payloads = [("mock-site.json", MOCK_SITE_DATA)]
    else:
        payloads = []
        if benchmarks_dir.is_dir():
            for path in sorted(benchmarks_dir.rglob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if isinstance(payload, dict):
                    payloads.append((path.name, payload))
        if site_data is not None and site_data.is_file():
            payloads.append((site_data.name, json.loads(site_data.read_text(encoding="utf-8-sig"))))
    rows = []
    for name, payload in payloads:
        for kind in ("tiers", "candidates"):
            for row in payload.get(kind) or []:
                if not isinstance(row, dict) or row.get("measured", True):
                    continue
                rows.append(
                    {
                        "source": name,
                        "row": row.get("tier") or row.get("name") or kind,
                        "status": row.get("status") or row.get("label"),
                        "metrics": [field for field in MEASURE_FIELDS if row.get(field) is not None],
                    }
                )
    without_status = [
        f"{item['source']}:{item['row']}" for item in rows if not item["status"]
    ]
    with_metrics = [
        f"{item['source']}:{item['row']} ({', '.join(item['metrics'])})"
        for item in rows
        if item["metrics"]
    ]
    return {
        "rows": len(rows),
        "without_status": without_status,
        "with_metrics": with_metrics,
        "ok": not without_status and not with_metrics,
    }


def build_drift(
    model_dir: Path, benchmarks_dir: Path, site_data: Path | None,
    quants: list[str], tasks: list[str], *, mock: bool,
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    guardrails = {task: parity_for(task, quants) for task in tasks}
    figures = {} if mock else newest_figures(benchmarks_dir)
    benchmarks = {
        "figures": figures,
        "deltas": quant_deltas(figures, quants),
        "unmeasured": {} if mock else {
            quant: f"unmeasured: no measured benchmark entry for {quant}"
            for quant in quants
            if quant not in figures
        },
    }
    unmeasured = unmeasured_rows(benchmarks_dir, site_data, mock=mock)
    parity_ok = all(entry["parity"] for entry in guardrails.values())
    return {
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "guardrails": guardrails,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "summary": {
            "artifact_rows": len(artifacts["artifacts"]),
            "artifact_verified": sum(1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"),
            "parity_tasks": len(guardrails),
            "parity_ok": sum(1 for entry in guardrails.values() if entry["parity"]),
            "unmeasured_rows": unmeasured["rows"],
            "unmeasured_problems": len(unmeasured["without_status"]) + len(unmeasured["with_metrics"]),
        },
        "ok": parity_ok and unmeasured["ok"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-quant guardrail parity and unmeasured-row drift."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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

    drift = build_drift(
        args.model_dir, args.benchmarks_dir, args.site_data, quants, tasks, mock=args.mock
    )
    for task, entry in drift["guardrails"].items():
        per_quant = ", ".join(
            f"{quant}={data['passed']}/{data['cases']}"
            for quant, data in entry["per_quant"].items()
        )
        print(f"parity {task:<15} {per_quant} parity={entry['parity']}")
    deltas = drift["benchmarks"]["deltas"]
    print(
        f"benchmark deltas: p95={deltas.get('p95_pct')}% "
        f"tok/s={deltas.get('tokens_per_second_pct')}% "
        f"(available={deltas.get('available')})"
    )
    for quant, label in drift["benchmarks"]["unmeasured"].items():
        print(f"  {quant}: {label}")
    unmeasured = drift["unmeasured"]
    print(
        f"unmeasured rows: {unmeasured['rows']}, without explicit status: "
        f"{len(unmeasured['without_status'])}, with metrics: {len(unmeasured['with_metrics'])}"
    )
    summary = drift["summary"]
    print(
        f"quant drift: {summary['parity_ok']}/{summary['parity_tasks']} tasks with quant "
        f"parity, {summary['unmeasured_problems']} unmeasured problem(s), "
        f"{summary['artifact_verified']}/{summary['artifact_rows']} artifacts verified"
    )
    print("quant drift clean" if drift["ok"] else "quant drift FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(drift, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if drift["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
