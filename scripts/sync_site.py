#!/usr/bin/env python3
"""Sync benchmark/eval JSON reports into the static site's data file.

The site reads `docs/data/benchmarks.js` (a JSON payload assigned to
`window.weightlessResults`) so it works from `file://` as well as GitHub
Pages. With no reports the script writes clearly labelled placeholder data:
tiers and candidate slots with null measurements, never invented numbers.

Usage:
    python scripts/sync_site.py
    python scripts/sync_site.py --benchmark reports/benchmark.json \
        --eval reports/eval.json
    python scripts/sync_site.py --check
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

from scripts import promotion_adapter
from scripts.check_push_readiness import placeholder_problems
from weightless.task_schema import (
    DEFAULT_TARGETS_CONFIG_PATH,
    TargetsConfig,
    load_targets_config,
)

SCHEMA_VERSION = 1
SITE_DATA_DIR = REPO_ROOT / "docs" / "data"
JSON_NAME = "benchmarks.json"
JS_NAME = "benchmarks.js"

TIER_FIELDS = (
    "tier",
    "description",
    "artifact_bytes",
    "artifact_human",
    "peak_rss_bytes",
    "peak_rss_human",
    "test_rows",
    "p95_latency_ms",
    "tokens_per_second",
    "tps_drop_pct",
    "verifier_pass_rate",
    "exact_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
    "gates",
    "passed",
    "cold_latency_ms",
    "mean_latency_ms",
    "budgets",
    "task_type",
)

ARTIFACT_FIELDS = (
    "name",
    "path",
    "role",
    "size_class",
    "quant",
    "artifact_bytes",
    "artifact_human",
    "gguf_files",
    "gguf_total_bytes",
    "task_type",
    "peak_rss_bytes",
    "peak_rss_human",
    "p95_latency_ms",
    "mean_latency_ms",
    "tokens_per_second",
    "format_valid_rate",
    "safety_compliance_rate",
    "verifier_pass_rate",
    "exact_match_rate",
    "tiers_passed",
    "tiers_total",
)

CANDIDATE_FIELDS = (
    "name",
    "role",
    "size_class",
    "quant",
    "artifact_bytes",
    "artifact_human",
    "gguf_files",
    "gguf_total_bytes",
    "total",
    "format_valid_rate",
    "safety_compliance_rate",
    "verifier_pass_rate",
    "exact_match_rate",
    "structural_match_rate",
    "p95_latency_ms",
    "mean_latency_ms",
    "tokens_per_second",
    "peak_rss_bytes",
    "peak_rss_human",
    "peak_rss_measured",
)

TASK_FIELDS = (
    "task_id",
    "task_type",
    "total",
    "verifier_pass_rate",
    "exact_match_rate",
    "structural_match_rate",
)


def load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def pick(row: dict, fields: tuple[str, ...]) -> dict:
    """Keep a stable field order, using null for anything the report omits."""
    return {field: row.get(field) for field in fields}


def candidate_entry(row: dict, measured: bool = True) -> dict:
    entry = pick(row, CANDIDATE_FIELDS)
    if entry["name"] is None and isinstance(row.get("model"), str):
        entry["name"] = row["model"]
    entry["measured"] = measured
    return entry


def row_measured(report_measured: bool, row: dict) -> bool:
    """A row keeps an explicit unmeasured flag; otherwise it inherits the report."""
    return report_measured and row.get("measured") is not False


def normalize_benchmark(payload: dict) -> dict:
    measured = not bool(payload.get("mock", False))
    tiers = []
    for tier in payload.get("tiers") or []:
        if isinstance(tier, dict):
            tiers.append(
                {**pick(tier, TIER_FIELDS), "measured": row_measured(measured, tier)}
            )
    artifacts = []
    for artifact in payload.get("artifacts") or []:
        if isinstance(artifact, dict):
            artifacts.append(
                {
                    **pick(artifact, ARTIFACT_FIELDS),
                    "measured": row_measured(measured, artifact),
                }
            )
    system = payload.get("system")
    return {
        "tiers": tiers,
        "artifacts": artifacts,
        "system": system if isinstance(system, dict) else None,
        "model_path": payload.get("model_path"),
    }


def normalize_eval(payload: dict) -> dict:
    measured = not bool(payload.get("mock", False))
    candidates: list[dict] = []
    tasks: list[dict] = []
    if isinstance(payload.get("candidates"), list):
        candidates = [
            candidate_entry(item, row_measured(measured, item))
            for item in payload["candidates"]
            if isinstance(item, dict)
        ]
        for task in payload.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            tasks.append(
                {
                    "task_id": task.get("task_id"),
                    "candidates": [
                        candidate_entry(item, row_measured(measured, item))
                        for item in task.get("candidates") or []
                        if isinstance(item, dict)
                    ],
                }
            )
    elif isinstance(payload.get("baseline"), dict) and isinstance(
        payload.get("student"), dict
    ):
        for role in ("baseline", "student"):
            metrics = payload[role]
            candidates.append(
                candidate_entry(
                    {**metrics, "name": metrics.get("model"), "role": role},
                    row_measured(measured, metrics),
                )
            )
    elif isinstance(payload.get("tasks"), list):
        for task in payload["tasks"]:
            if isinstance(task, dict):
                tasks.append(pick(task, TASK_FIELDS))
    return {"candidates": candidates, "tasks": tasks}


def placeholder_candidate(name: str, role: str) -> dict:
    entry: dict = {field: None for field in CANDIDATE_FIELDS}
    entry.update({"name": name, "role": role, "measured": False})
    return entry


def sample_sections(targets: TargetsConfig | None = None) -> dict:
    """Clearly labelled placeholders: structure without invented measurements."""
    tiers = []
    if targets is not None:
        for name, tier in targets.tiers.items():
            entry: dict = {field: None for field in TIER_FIELDS}
            entry.update(
                {
                    "tier": name,
                    "description": tier.description,
                    "budgets": {
                        "ram_gb": tier.memory_envelope.ram_gb,
                        "vram_gb": tier.memory_envelope.vram_gb,
                        "storage_gb": tier.memory_envelope.storage_gb,
                        "max_p95_latency_ms": (
                            tier.benchmark_thresholds.max_p95_latency_ms
                        ),
                        "min_task_accuracy": (
                            tier.benchmark_thresholds.min_task_accuracy
                        ),
                        "min_validation_pass_rate": (
                            tier.benchmark_thresholds.min_validation_pass_rate
                        ),
                    },
                    "measured": False,
                }
            )
            tiers.append(entry)
    return {
        "tiers": tiers,
        "artifacts": [],
        "system": None,
        "model_path": None,
        "candidates": [
            placeholder_candidate("baseline small model", "baseline"),
            placeholder_candidate("fine-tuned student", "student"),
            placeholder_candidate("quantized student", "quantized"),
        ],
        "tasks": [],
    }


def classify_report(payload: dict) -> str:
    """Name the report family from its top-level keys."""
    if payload.get("kind") == "pipeline-smoke" or payload.get("status") == "smoke":
        return "summary"
    if "tiers" in payload or "artifacts" in payload:
        return "benchmark"
    if "candidates" in payload or "baseline" in payload or "tasks" in payload:
        return "eval"
    raise ValueError("unrecognized report: expected benchmark or eval JSON")


def latest_report(directory: Path) -> Path:
    """Newest JSON report in a directory, by modification time."""
    reports = sorted(
        directory.glob("*.json"),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    if not reports:
        raise FileNotFoundError(f"no JSON reports in {directory}")
    return reports[0]


def merge_pipeline_summary(sections: dict, payload: dict) -> None:
    """Merge a run_pipeline summary without ever promoting it to measured."""
    for key in ("tiers", "artifacts", "candidates", "tasks"):
        items = [
            {**item, "measured": bool(item.get("measured", False))}
            for item in payload.get(key) or []
            if isinstance(item, dict)
        ]
        if items:
            sections[key] = items


def collect_directory_reports(directory: Path) -> dict[str, list[Path]]:
    """Group JSON reports in a directory by family, oldest first."""
    grouped: dict[str, list[Path]] = {"benchmark": [], "eval": [], "summary": []}
    for path in sorted(
        directory.glob("*.json"), key=lambda item: (item.stat().st_mtime, item.name)
    ):
        try:
            kind = classify_report(load_json(path))
        except (TypeError, ValueError):
            continue
        grouped[kind].append(path)
    return grouped


def build_site_data(
    benchmark_path: Path | None = None,
    eval_path: Path | None = None,
    targets: TargetsConfig | None = None,
    summary_path: Path | None = None,
    latest_path: Path | None = None,
    report_dir: Path | None = None,
) -> dict:
    sections = sample_sections(targets)
    ingestion: list[dict] = []
    state = {"smoke": False, "measured": False, "mock": False}

    def ingest(kind: str, path: Path, payload: dict) -> None:
        is_mock = bool(payload.get("mock", False))
        if kind == "benchmark":
            normalized = normalize_benchmark(payload)
            if normalized["tiers"]:
                # A partial report must not drop the pending tiers: keep every
                # configured tier it does not mention (the payload note promises
                # that sections without a report keep pending values).
                reported = {row["tier"] for row in normalized["tiers"]}
                pending = [
                    row for row in sections["tiers"] if row["tier"] not in reported
                ]
                sections["tiers"] = normalized["tiers"] + pending
            if normalized["artifacts"]:
                sections["artifacts"] = normalized["artifacts"]
            if normalized["system"]:
                sections["system"] = normalized["system"]
            if normalized["model_path"]:
                sections["model_path"] = normalized["model_path"]
            if not is_mock:
                state["measured"] = True
        elif kind == "eval":
            normalized = normalize_eval(payload)
            if normalized["candidates"]:
                sections["candidates"] = normalized["candidates"]
            if normalized["tasks"]:
                sections["tasks"] = normalized["tasks"]
            if not is_mock:
                state["measured"] = True
        else:
            merge_pipeline_summary(sections, payload)
            state["smoke"] = payload.get("status") == "smoke"
        if is_mock:
            state["mock"] = True
        ingestion.append(
            {
                "path": str(path),
                "kind": kind,
                "generated_at": payload.get("generated_at"),
                "measured": kind != "summary" and not is_mock,
                "mock": is_mock,
            }
        )

    # Lowest precedence first: explicit summary, directory reports, latest,
    # then explicit benchmark/eval paths.
    if summary_path is not None:
        ingest("summary", summary_path, load_json(summary_path))
    if report_dir is not None:
        grouped = collect_directory_reports(report_dir)
        for kind in ("summary", "benchmark", "eval"):
            for path in grouped[kind]:
                ingest(kind, path, load_json(path))
    if latest_path is not None:
        payload = load_json(latest_path)
        try:
            kind = classify_report(payload)
        except ValueError as exc:
            raise ValueError(f"{latest_path}: {exc}") from exc
        ingest(kind, latest_path, payload)
    if benchmark_path is not None:
        ingest("benchmark", benchmark_path, load_json(benchmark_path))
    if eval_path is not None:
        ingest("eval", eval_path, load_json(eval_path))

    sources = list(dict.fromkeys(item["path"] for item in ingestion))
    if not sources:
        status = "sample"
    elif state["measured"]:
        status = "synced"
    elif state["smoke"]:
        status = "smoke"
    elif state["mock"]:
        status = "mock"
    else:
        status = "synced"
    if status == "sample":
        note = (
            "No benchmark or evaluation run has been recorded yet. "
            "Every figure is pending."
        )
    elif status == "smoke":
        note = (
            "Smoke run from the pipeline (mock): the wiring is exercised, but "
            "the figures are not model measurements."
        )
    elif status == "mock":
        note = (
            "Mock run reports: the wiring is exercised, but the figures are "
            "not model measurements."
        )
    else:
        note = "Synced from report files. Sections without a report keep pending values."
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "generated_by": "scripts/sync_site.py",
        "sources": sources,
        "ingestion": ingestion,
        "note": note,
        **sections,
    }


def render_js(data: dict) -> str:
    return (
        "/* Generated by scripts/sync_site.py. Do not edit by hand. */\n"
        f"window.weightlessResults = {json.dumps(data, indent=2)};\n"
    )


def data_is_current(data: dict, out_dir: Path = SITE_DATA_DIR) -> bool:
    path = out_dir / JSON_NAME
    if not path.is_file():
        return False
    try:
        return load_json(path) == data
    except (TypeError, ValueError):
        return False


def write_site_data(data: dict, out_dir: Path = SITE_DATA_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_NAME
    js_path = out_dir / JS_NAME
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    js_path.write_text(render_js(data), encoding="utf-8")
    return json_path, js_path


def verify_site_data(out_dir: Path = SITE_DATA_DIR) -> list[str]:
    """Check the payloads exist, parse, are referenced, and stay honest."""
    problems: list[str] = []
    json_path = out_dir / JSON_NAME
    js_path = out_dir / JS_NAME
    for path in (json_path, js_path):
        if not path.is_file():
            problems.append(f"missing {path}")
    index = out_dir.parent / "index.html"
    if index.is_file() and f"data/{JS_NAME}" not in index.read_text(encoding="utf-8-sig"):
        problems.append(f"index.html does not reference data/{JS_NAME}")
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        js_text = js_path.read_text(encoding="utf-8")
        js_payload = json.loads(js_text[js_text.index("{") : js_text.rindex("}") + 1])
    except (ValueError, OSError):
        problems.append("site payload is not valid JSON")
        return problems
    if payload != js_payload:
        problems.append(f"{js_path.name} does not match {json_path.name}")
    for name, item in ((json_path.name, payload), (js_path.name, js_payload)):
        if isinstance(item, dict):
            problems.extend(
                f"{name}: {problem}" for problem in placeholder_problems(item)
            )
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync benchmark/eval JSON reports into the static site data."
    )
    parser.add_argument(
        "--benchmark", type=Path, help="benchmark JSON written by bench_targets.py"
    )
    parser.add_argument(
        "--eval", type=Path, help="evaluation JSON written by eval_model.py"
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="pipeline summary JSON written by run_pipeline.py --smoke",
    )
    parser.add_argument(
        "--from-dir",
        type=Path,
        help="ingest every JSON report in a directory, oldest first",
    )
    parser.add_argument(
        "--targets-config",
        type=Path,
        default=DEFAULT_TARGETS_CONFIG_PATH,
        help="tier definitions used for placeholder budgets",
    )
    parser.add_argument("--out-dir", type=Path, default=SITE_DATA_DIR)
    parser.add_argument(
        "--promote-report",
        action="append",
        default=[],
        type=Path,
        metavar="JSON",
        help=(
            "provenance-gated evaluation report to merge into the current "
            "ledger (never raw eval JSON)"
        ),
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="ingest the newest JSON report under --reports-dir",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("artifacts/benchmarks"),
        help="directory searched by --latest",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 when the site data is missing or out of date",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="after writing, check the payloads parse and the page references them",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the payload without writing files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in (args.benchmark, args.eval, args.summary):
        if path is not None and not path.is_file():
            parser.error(f"report not found: {path}")
    if args.from_dir is not None and not args.from_dir.is_dir():
        parser.error(f"report directory not found: {args.from_dir}")

    if args.promote_report:
        ledger_path = args.out_dir / JSON_NAME
        if not ledger_path.is_file():
            parser.error(f"cannot promote without the current ledger: {ledger_path}")
        try:
            current = load_json(ledger_path)
        except (TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        rows = []
        for path in args.promote_report:
            if not path.is_file():
                parser.error(f"promotion report not found: {path}")
            report = load_json(path)
            try:
                rows.append(promotion_adapter.adapt_report(report))
            except promotion_adapter.PromotionError as exc:
                print(f"error: {path}: {exc}", file=sys.stderr)
                return 2
        merged = promotion_adapter.merge_rows(current, rows)
        if args.dry_run:
            print(json.dumps(merged, indent=2))
            return 0
        json_out, js_out = write_site_data(merged, args.out_dir)
        if args.verify:
            problems = verify_site_data(args.out_dir)
            if problems:
                for problem in problems:
                    print(f"error: {problem}", file=sys.stderr)
                return 1
        print(f"promoted {len(rows)} row(s): {json_out}, {js_out}")
        return 0

    targets = load_targets_config(args.targets_config)
    latest_path = None
    if args.latest:
        try:
            latest_path = latest_report(args.reports_dir)
        except FileNotFoundError as exc:
            parser.error(str(exc))
    try:
        data = build_site_data(
            args.benchmark, args.eval, targets, args.summary, latest_path, args.from_dir
        )
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(json.dumps(data, indent=2))
        return 0
    if args.check:
        committed = args.out_dir / JSON_NAME
        has_sources = any(
            value is not None
            for value in (
                args.benchmark,
                args.eval,
                args.summary,
                args.from_dir,
                latest_path,
            )
        )
        if not has_sources and committed.is_file():
            try:
                status = load_json(committed).get("status")
            except (TypeError, ValueError):
                status = None
            if status not in (None, "sample"):
                # No report inputs were given, so there is nothing to rebuild
                # from; validate the committed payload instead of calling it
                # stale against an empty sample.
                problems = verify_site_data(args.out_dir)
                if problems:
                    for problem in problems:
                        print(f"error: {problem}", file=sys.stderr)
                    return 1
                print(
                    f"site data is current: {committed} "
                    "(validated; pass report paths to check against sources)"
                )
                return 0
        if data_is_current(data, args.out_dir):
            print(f"site data is up to date: {args.out_dir / JSON_NAME}")
            return 0
        print(
            "site data is stale: run python scripts/sync_site.py",
            file=sys.stderr,
        )
        return 1

    json_path, js_path = write_site_data(data, args.out_dir)
    if args.verify:
        problems = verify_site_data(args.out_dir)
        if problems:
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            return 1
    print(
        f"status: {data['status']} "
        f"({len(data['tiers'])} tiers, {len(data['artifacts'])} artifacts, "
        f"{len(data['candidates'])} candidates, {len(data['tasks'])} tasks)"
    )
    print(f"wrote: {json_path}, {js_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
