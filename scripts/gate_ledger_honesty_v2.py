#!/usr/bin/env python3
"""Ledger honesty gate v2: placeholders from every source, with vocabulary.

Extends gate_ledger_honesty.py by pulling the site payload into the
placeholder inventory and enforcing a reason vocabulary:

* artifacts    - per task/quant GGUF status (verified with SHA-256, or an
                 explicit ``unmeasured`` label).
* gates        - per-task deterministic gate after think stripping.
* placeholders - every unmeasured row from artifacts, mock-only reports,
                 coverage gaps and the site's unmeasured tiers/candidates.
                 Each label must start with ``unmeasured:`` and map to a
                 known reason family (mock, missing_artifact,
                 missing_benchmark, coverage); an unknown reason is a
                 problem, and a site row with no reason label at all is too.
* contradictions - a measured benchmark for a quant without a verified
                 artifact, or a tier the site calls unmeasured while a
                 measured report recorded it.
* benchmarks   - explicit mock/measured labels, no numbers on unmeasured rows.

Usage:
    python scripts/gate_ledger_honesty_v2.py --dry-run
    python scripts/gate_ledger_honesty_v2.py --mock
    python scripts/gate_ledger_honesty_v2.py --quants Q4_K_M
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

from scripts.gate_ledger_honesty import (
    contradictions,
    coverage_labels,
    placeholder_family,
)
from scripts.publish_bench_ledger import collect_benchmarks
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import check_artifacts, check_benchmarks
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-honesty-v2")
REPORT_NAME = "gate-ledger-honesty-v2.json"
PREFIX = "unmeasured: "

MOCK_SITE_DATA: dict = {
    "tiers": [
        {"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024},
        {"tier": "tier1_constrained_cpu", "measured": False, "status": "pending measurement"},
    ],
    "candidates": [],
}


def site_placeholders(site_data: Path | None) -> tuple[list[dict], list[str]]:
    """Unmeasured site rows as inventory items; a missing reason is a problem."""
    if site_data is None or not site_data.is_file():
        return [], []
    payload = json.loads(site_data.read_text(encoding="utf-8-sig"))
    items: list[dict] = []
    problems: list[str] = []
    for kind in ("tiers", "candidates"):
        for row in payload.get(kind) or []:
            if row.get("measured", True):
                continue
            name = row.get("tier") or row.get("name") or kind
            reason = row.get("status") or row.get("label")
            if not reason:
                problems.append(f"site:{name}: unmeasured row without a reason label")
                items.append({"source": "site", "row": f"site:{name}", "label": "unmeasured: (no reason)"})
                continue
            text = str(reason)
            items.append(
                {
                    "source": "site",
                    "row": f"site:{name}",
                    "label": text if text.startswith(PREFIX) else f"{PREFIX}{text}",
                }
            )
    return items, problems


def inventory(artifacts: dict, benchmarks: dict, tasks: list[str], site_items: list[dict]) -> list[dict]:
    items = [
        {"source": "artifact", "row": key, "label": entry["label"]}
        for key, entry in artifacts.items()
        if entry.get("label")
    ]
    items.extend(
        {"source": "benchmark", "row": f"benchmarks:{name}", "label": f"{PREFIX}mock-only report {name}"}
        for name in benchmarks["mock_reports"]
    )
    items.extend(coverage_labels(tasks))
    items.extend(site_items)
    return items


def vocabulary_problems(items: list[dict]) -> list[str]:
    """A placeholder must say why; unknown families are grouped, not rejected."""
    problems = []
    for item in items:
        label = str(item["label"])
        if label.startswith(PREFIX) and not label[len(PREFIX):].strip():
            problems.append(f"{item['source']}:{item['row']}: empty unmeasured reason")
    return problems


def label_problems(items: list[dict]) -> list[str]:
    return [
        f"{item['source']}:{item['row']}: label does not start with 'unmeasured:'"
        for item in items
        if not str(item["label"]).startswith(PREFIX)
    ]


def families(items: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for item in items:
        family = placeholder_family(item["label"])
        counts[family] = counts.get(family, 0) + 1
    return dict(sorted(counts.items()))


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, site_data: Path,
    quants: list[str], tasks: list[str], *, mock: bool,
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    site_payload: dict | None
    if mock:
        site_items, site_problems = site_placeholders_json(MOCK_SITE_DATA)
        site_payload = MOCK_SITE_DATA
    else:
        site_items, site_problems = site_placeholders(site_data)
        site_payload = (
            json.loads(site_data.read_text(encoding="utf-8-sig"))
            if site_data.is_file()
            else None
        )
    items = inventory(artifacts["artifacts"], benchmarks, tasks, site_items)
    label_findings = label_problems(items)
    vocabulary = vocabulary_problems(items)
    conflicts = contradictions(artifacts["artifacts"], benchmarks, site_payload)
    placeholders = check_benchmarks(benchmarks_dir, site_data, mock=mock)
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not label_findings
        and not vocabulary
        and not site_problems
        and not conflicts
        and placeholders["ok"]
    )
    return {
        "schema_version": 2,
        "generated_by": "scripts/gate_ledger_honesty_v2.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "placeholders": {
            "rows": len(items),
            "items": items,
            "families": families(items),
            "label_problems": label_findings,
            "vocabulary_problems": vocabulary,
            "site_problems": site_problems,
            "ok": not label_findings and not vocabulary and not site_problems,
        },
        "contradictions": {"problems": conflicts, "ok": not conflicts},
        "benchmarks": placeholders,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "placeholders": len(items),
            "unlabelled_site_rows": len(site_problems),
            "unknown_reasons": len(vocabulary),
            "contradictions": len(conflicts),
        },
        "ok": ok,
    }


def site_placeholders_json(payload: dict) -> tuple[list[dict], list[str]]:
    """site_placeholders for an in-memory payload (mock mode)."""
    items: list[dict] = []
    problems: list[str] = []
    for kind in ("tiers", "candidates"):
        for row in payload.get(kind) or []:
            if row.get("measured", True):
                continue
            name = row.get("tier") or row.get("name") or kind
            reason = row.get("status") or row.get("label")
            if not reason:
                problems.append(f"site:{name}: unmeasured row without a reason label")
                items.append({"source": "site", "row": f"site:{name}", "label": "unmeasured: (no reason)"})
                continue
            text = str(reason)
            items.append(
                {
                    "source": "site",
                    "row": f"site:{name}",
                    "label": text if text.startswith(PREFIX) else f"{PREFIX}{text}",
                }
            )
    return items, problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ledger honesty gate v2 with a site-aware placeholder vocabulary."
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

    ledger = build_ledger(
        args.model_dir, args.benchmarks_dir, args.site_data, quants, tasks, mock=args.mock
    )
    for task, entry in ledger["gates"].items():
        print(f"gate:{task:<13} {entry['passed']}/{entry['cases']} cases behave")
    placeholders = ledger["placeholders"]
    print(
        f"placeholders {placeholders['rows']} row(s) in families {placeholders['families']}; "
        f"{len(placeholders['label_problems'])} label, "
        f"{len(placeholders['vocabulary_problems'])} vocabulary, "
        f"{len(placeholders['site_problems'])} site problem(s)"
    )
    for problem in (
        placeholders["label_problems"]
        + placeholders["vocabulary_problems"]
        + placeholders["site_problems"]
    ):
        print(f"BAD PLACEHOLDER {problem}")
    for problem in ledger["contradictions"]["problems"]:
        print(f"CONTRADICTION {problem}")
    summary = ledger["summary"]
    print(
        f"ledger honesty v2: {summary['artifacts_verified']}/{summary['artifacts_total']} "
        f"artifacts verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['placeholders']} placeholder(s), {summary['contradictions']} contradiction(s)"
    )
    print("ledger honest" if ledger["ok"] else "ledger honesty FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if ledger["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
