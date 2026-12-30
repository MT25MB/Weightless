#!/usr/bin/env python3
"""Side-by-side quantization profiler for Weightless GGUFs.

Measures wall-clock latency, token throughput, peak process memory and
guardrail pass rate for each quant/task pair. Mock mode is fully offline;
real mode starts llama-server for each GGUF.

Usage:
    python scripts/profile_quants.py --mock
    python scripts/profile_quants.py --quant Q8_0,Q4_K_M \
        --tasks cli_helper,json_formatter,regex_builder `
        --server C:/tools/llama.cpp/llama-server.exe
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts.export_quant import human_size
from scripts.filter_data import RowValidator, filter_rows
from weightless.guardrails import strip_reasoning
from weightless.perf import current_peak_rss_bytes, percentile
from weightless.router import QUANTS, WeightlessRouter
from weightless.storage import drive_problems
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder", "sql_query", "shell_pipeline", "identity")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_REPORT_DIR = Path("artifacts/benchmarks")
DEFAULT_SERVER = Path(r"C:\tools\llama.cpp\llama-server.exe")
DEFAULT_PORT = 8090


@dataclass
class QuantProfile:
    quant: str
    task: str
    measured: bool
    mock: bool
    rows: int = 0
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    mean_latency_ms: float | None = None
    tokens_per_second: float | None = None
    peak_rss_bytes: int | None = None
    guardrail_pass_rate: float | None = None
    artifact_bytes: int | None = None
    note: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["peak_rss_human"] = (
            human_size(self.peak_rss_bytes) if self.peak_rss_bytes else None
        )
        data["artifact_human"] = (
            human_size(self.artifact_bytes) if self.artifact_bytes else None
        )
        return data


def load_rows(task: str) -> list[dict]:
    """Validated golden rows for one task."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    path = GOLDEN_DIR / f"{task}.jsonl"
    parsed = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    rows, _ = filter_rows(parsed, RowValidator(config, dedupe=False))
    return rows


def mock_predictor(rows: list[dict]):
    """Deterministic offline stand-in: echo each row's reference answer."""
    answers = {row["prompt"]: row["response"] for row in rows}
    return lambda prompt: answers.get(prompt, "")


def start_server(server: Path, gguf: Path, port: int) -> subprocess.Popen:
    process = subprocess.Popen(
        [
            str(server),
            "-m", str(gguf),
            "--port", str(port),
            "--ctx-size", "2048",
            "-n", "64",
            "--no-webui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(90):
        time.sleep(1)
        try:
            urllib.request.urlopen(f"{base}/health", timeout=2).close()
            return process
        except OSError:
            continue
    process.terminate()
    raise RuntimeError("llama-server did not become ready")


def server_peak_rss(process: subprocess.Popen) -> int | None:
    """Peak working set of the served model process, when psutil exists."""
    try:
        import psutil
    except ImportError:
        return None
    try:
        info = psutil.Process(process.pid).memory_info()
    except psutil.Error:
        return None
    return int(getattr(info, "peak_wset", info.rss))


def profile_task(
    quant: str,
    task: str,
    predict,
    artifact_bytes: int,
    *,
    mock: bool,
    peak_rss_bytes: int | None = None,
) -> QuantProfile:
    """Time every row, validate every answer, and summarize one pair."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    rows = load_rows(task)
    latencies: list[float] = []
    outputs: list[str] = []
    errors = 0
    for row in rows:
        start = time.perf_counter()
        try:
            output = predict(row["prompt"])
        except Exception as exc:  # noqa: BLE001 - one bad call must not kill the profile
            print(f"warning: predictor failed: {exc}", file=sys.stderr)
            output = ""
            errors += 1
        latencies.append((time.perf_counter() - start) * 1000)
        outputs.append(output)
    # Serving strips reasoning before the guardrail runs, so the pass rate must
    # judge the stripped answer too.
    passed = sum(
        1
        for row, output in zip(rows, outputs)
        if validator.validate({**row, "response": strip_reasoning(output)}) is None
    )
    tokens = sum(max(1, len(text.split())) for text in outputs)
    seconds = sum(latencies) / 1000
    return QuantProfile(
        quant=quant,
        task=task,
        measured=True,
        mock=mock,
        rows=len(rows),
        p50_latency_ms=percentile(latencies, 0.50),
        p95_latency_ms=percentile(latencies, 0.95),
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        tokens_per_second=tokens / seconds if seconds > 0 else 0.0,
        peak_rss_bytes=(
            peak_rss_bytes if peak_rss_bytes is not None else current_peak_rss_bytes()
        ),
        guardrail_pass_rate=passed / len(rows) if rows else 0.0,
        artifact_bytes=artifact_bytes,
        note=f"{errors} prediction error(s)" if errors else "",
    )


def placeholder(quant: str, task: str, note: str) -> QuantProfile:
    """An unmeasured row: labelled, with no invented metrics."""
    return QuantProfile(quant=quant, task=task, measured=False, mock=False, note=note)


PROFILE_METRIC_FIELDS = (
    "p50_latency_ms",
    "p95_latency_ms",
    "mean_latency_ms",
    "tokens_per_second",
    "peak_rss_bytes",
    "guardrail_pass_rate",
    "artifact_bytes",
)
# A row that claims a measurement must carry the core timing figures.
MEASURED_REQUIRED_FIELDS = (
    "p95_latency_ms",
    "mean_latency_ms",
    "tokens_per_second",
    "guardrail_pass_rate",
)


def validate_profile_report(payload: object) -> list[str]:
    """Return schema problems in a quantization profile report (empty when valid)."""
    if not isinstance(payload, dict):
        return ["report is not an object"]
    problems: list[str] = []
    for name in ("generated_at", "mock"):
        if name not in payload:
            problems.append(f"missing field: {name}")
    if not isinstance(payload.get("mock"), bool):
        problems.append("mock must be a boolean")
    results = payload.get("results")
    if not isinstance(results, list):
        return problems + ["results must be a list"]
    for index, row in enumerate(results):
        if not isinstance(row, dict):
            problems.append(f"results[{index}] is not an object")
            continue
        for name in ("quant", "task"):
            if not isinstance(row.get(name), str) or not row[name]:
                problems.append(f"results[{index}].{name} must be a non-empty string")
        if not isinstance(row.get("measured"), bool):
            problems.append(f"results[{index}].measured must be a boolean")
            continue
        if not row["measured"]:
            for field_name in PROFILE_METRIC_FIELDS:
                if row.get(field_name) is not None:
                    problems.append(
                        f"results[{index}]: unmeasured but has {field_name}"
                    )
        else:
            for field_name in MEASURED_REQUIRED_FIELDS:
                if row.get(field_name) is None:
                    problems.append(
                        f"results[{index}]: measured but missing {field_name}"
                    )
    return problems


def profile(
    quants: list[str],
    tasks: list[str],
    model_dir: Path,
    *,
    mock: bool,
    server: Path = DEFAULT_SERVER,
    port: int = DEFAULT_PORT,
) -> list[QuantProfile]:
    profiles: list[QuantProfile] = []
    router = WeightlessRouter(home=model_dir)
    for quant in quants:
        if mock:
            for task in tasks:
                rows = load_rows(task)
                profiles.append(
                    profile_task(quant, task, mock_predictor(rows), 0, mock=True)
                )
            continue
        try:
            gguf = router.model_path(tasks[0], quant)
        except (FileNotFoundError, ValueError) as exc:
            profiles.extend(placeholder(quant, task, str(exc)) for task in tasks)
            continue
        try:
            process = start_server(server, gguf, port)
        except (OSError, RuntimeError) as exc:
            profiles.extend(
                placeholder(quant, task, f"llama-server failed to start: {exc}")
                for task in tasks
            )
            continue
        try:
            predict = em.make_http_predictor(
                str(gguf), f"http://127.0.0.1:{port}/v1", num_ctx=2048
            )
            for task in tasks:
                profiles.append(
                    profile_task(
                        quant,
                        task,
                        predict,
                        gguf.stat().st_size,
                        mock=False,
                        peak_rss_bytes=server_peak_rss(process),
                    )
                )
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return profiles


def _fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def render_markdown(profiles: list[QuantProfile], model_dir: Path, mock: bool) -> str:
    lines = [
        "# Weightless quantization profile",
        "",
        f"- Artifact root: `{model_dir}`",
        f"- Mock run: {mock}",
        "- Throughput uses a word-count token proxy.",
        "",
        "| Quant | Task | p95 (ms) | mean (ms) | tok/s | Peak RSS | Guardrail pass | Artifact | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in profiles:
        if item.measured:
            status = "measured"
            cells = (
                f"{_fmt(item.p95_latency_ms, '.2f')} | "
                f"{_fmt(item.mean_latency_ms, '.2f')} | "
                f"{_fmt(item.tokens_per_second, '.1f')} | "
                f"{human_size(item.peak_rss_bytes) if item.peak_rss_bytes else '-'} | "
                f"{_fmt(item.guardrail_pass_rate, '.1%')} | "
                f"{human_size(item.artifact_bytes) if item.artifact_bytes else 'n/a'}"
            )
        else:
            status = "unmeasured placeholder"
            cells = "- | - | - | - | - | -"
        lines.append(f"| {item.quant} | {item.task} | {cells} | {status} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile Q8_0 vs Q4_K_M across tasks."
    )
    parser.add_argument("--quant", default="Q8_0,Q4_K_M", help="comma-separated quant list")
    parser.add_argument("--tasks", default=",".join(TASKS), help="comma-separated task list")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline deterministic run")
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    return parser


def model_dir_problems(model_dir: Path, *, mock: bool) -> list[str]:
    """Models must live on D:; --mock labels a C: allowance for tests."""
    problems = drive_problems(model_dir)
    if problems and mock:
        print(f"mock: C: path allowed for tests ({model_dir})", file=sys.stderr)
        return []
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    quants = [item.strip() for item in args.quant.split(",") if item.strip()]
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in quants if item not in QUANTS] + [
        item for item in tasks if item not in TASKS
    ]
    if unknown:
        parser.error(f"unknown quant or task: {unknown}")
    if not args.dry_run:
        problems = model_dir_problems(args.model_dir, mock=args.mock)
        if problems:
            parser.error("; ".join(problems) + " (models belong on D:)")
    if args.dry_run:
        print(f"[dry-run] no files written: {len(quants) * len(tasks)} profile rows")
        for quant in quants:
            for task in tasks:
                print(f"profile: {quant}/{task}")
        return 0
    profiles = profile(
        quants, tasks, args.model_dir, mock=args.mock, server=args.server, port=args.port
    )
    json_path, md_path = em.timestamped_report_paths(args.report_dir, "quant-profile")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": em.utc_timestamp(),
        "mock": args.mock,
        "model_dir": str(args.model_dir),
        "results": [item.to_dict() for item in profiles],
    }
    problems = validate_profile_report(payload)
    if problems:
        print(f"error: profile report failed its own schema: {problems}", file=sys.stderr)
        return 1
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown = render_markdown(profiles, args.model_dir, args.mock)
    md_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"reports: {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
