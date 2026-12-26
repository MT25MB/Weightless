"""Fast offline tests for tier benchmarking, gates, and report output."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import bench_targets as bt
from scripts import eval_model as em
from scripts import generate_data as gd
from weightless.task_schema import load_targets_config, load_task_config


def make_row(prompt: str) -> dict:
    return {
        "prompt": prompt,
        "response": gd.deterministic_mock_response(prompt),
        "task_id": "cli_helper_v1",
        "teacher_model": "local-teacher",
    }


@pytest.fixture
def config():
    return load_task_config()


@pytest.fixture
def targets():
    return load_targets_config()


@pytest.fixture
def prompts():
    return [
        "Find all .log files larger than 100MB modified in the last 7 days",
        "Show the top 10 processes by memory usage on Linux",
    ]


@pytest.fixture
def rows(prompts):
    return [make_row(prompt) for prompt in prompts]


def minimal_report() -> dict:
    tier = {
        "tier": "t",
        "artifact_bytes": 1,
        "artifact_human": "1 B",
        "peak_rss_bytes": 1,
        "peak_rss_human": "1 B",
        "test_rows": 1,
        "p95_latency_ms": 1.0,
        "mean_latency_ms": 1.0,
        "tokens_per_second": 1.0,
        "verifier_pass_rate": 0.5,
        "exact_match_rate": 0.5,
        "format_valid_rate": 0.5,
        "safety_compliance_rate": 0.5,
        "gates": {"a": True},
        "passed": True,
        "budgets": {},
    }
    return {
        "generated_at": "t",
        "mock": True,
        "model_path": "m",
        "all_tiers_pass": True,
        "tiers": [tier],
    }


def test_validate_report_accepts_a_complete_report():
    assert bt.validate_report(minimal_report()) == []
    assert bt.validate_report({**minimal_report(), "tiers": []}) == []


def test_validate_report_flags_schema_drift():
    report = minimal_report()
    del report["tiers"][0]["p95_latency_ms"]
    report["tiers"][0]["gates"] = {"a": False}
    report["tiers"][0]["verifier_pass_rate"] = 1.5
    report["mock"] = "yes"
    report["all_tiers_pass"] = False

    problems = " ".join(bt.validate_report(report))

    assert "missing field: p95_latency_ms" in problems
    assert "passed does not match its gates" in problems
    assert "verifier_pass_rate must be in [0, 1]" in problems
    assert "mock must be a boolean" in problems


def test_validate_report_flags_bad_timing_fields():
    report = minimal_report()
    report["tiers"][0]["p95_latency_ms"] = -1
    report["tiers"][0]["tokens_per_second"] = "fast"
    report["tiers"][0]["cold_latency_ms"] = -5

    problems = " ".join(bt.validate_report(report))

    assert "p95_latency_ms must be >= 0" in problems
    assert "tokens_per_second must be a number" in problems
    assert "cold_latency_ms must be a non-negative number" in problems


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda report: "nope", "report is not an object"),
        (lambda report: {**report, "tiers": {}}, "tiers must be a list"),
        (lambda report: {**report, "tiers": ["t"]}, "tier[0] is not an object"),
        (
            lambda report: {
                **report,
                "tiers": [{**report["tiers"][0], "gates": {}}],
            },
            "gates must be a non-empty object",
        ),
        (
            lambda report: {
                **report,
                "tiers": [{**report["tiers"][0], "verifier_pass_rate": True}],
            },
            "verifier_pass_rate must be a number",
        ),
        (
            lambda report: {
                **report,
                "tiers": [{**report["tiers"][0], "mean_latency_ms": -2}],
            },
            "mean_latency_ms must be >= 0",
        ),
        (
            lambda report: {
                **report,
                "tiers": [{**report["tiers"][0], "cold_latency_ms": "cold"}],
            },
            "cold_latency_ms must be a non-negative number",
        ),
    ],
)
def test_validate_report_flags_structural_drift(mutate, expected):
    problems = " ".join(bt.validate_report(mutate(minimal_report())))

    assert expected in problems


def test_written_reports_satisfy_the_validator(tmp_path, targets, rows, config):
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: "find . -type f",
        artifact_bytes=1024,
        peak_rss_bytes=1024**2,
    )
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"

    bt.write_reports([result], Path("artifact"), json_path, md_path, mock=True)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert bt.validate_report(payload) == []


def test_reports_for_both_quant_targets_pass_the_schema(tmp_path, targets, rows, config):
    for name in ("student-q8_0.gguf", "student-q4_k_m.gguf"):
        artifact = tmp_path / name
        artifact.write_bytes(b"x")
        result = bt.benchmark_tier(
            "tier1_constrained_cpu",
            targets.tiers["tier1_constrained_cpu"],
            config,
            rows,
            lambda prompt: "find . -type f",
            artifact_bytes=artifact.stat().st_size,
            peak_rss_bytes=1024**2,
        )
        json_path = tmp_path / f"{name}.json"
        bt.write_reports(
            [result], artifact, json_path, tmp_path / f"{name}.md", mock=True
        )

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert bt.validate_report(payload) == []
        assert payload["mock"] is True
        assert name in payload["model_path"]


def write_test_rows(tmp_path, rows):
    path = tmp_path / "test.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return path


def test_baseline_mode_writes_one_report_per_model(tmp_path, rows):
    data = write_test_rows(tmp_path, rows)

    code = bt.main(
        [
            "--test-data", str(data), "--mock",
            "--baseline", "base=qwen-base",
            "--baseline", "teacher=qwen-teacher",
            "--report-dir", str(tmp_path),
        ]
    )

    assert code == 0
    reports = sorted(tmp_path.glob("benchmark-*.json"))
    assert len(reports) == 2
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in reports]
    assert {payload["model_path"] for payload in payloads} == {
        "qwen-base",
        "qwen-teacher",
    }
    assert {payload["mock"] for payload in payloads} == {True}
    assert all(bt.validate_report(payload) == [] for payload in payloads)


def test_baseline_dry_run_writes_nothing(tmp_path, rows, capsys):
    data = write_test_rows(tmp_path, rows)

    code = bt.main(
        ["--test-data", str(data), "--mock", "--baseline", "base=qwen-base",
         "--dry-run", "--report-dir", str(tmp_path)]
    )

    assert code == 0
    assert "base -> qwen-base" in capsys.readouterr().out
    assert not list(tmp_path.glob("benchmark-*"))


def test_target_group_limits_tiers(tmp_path, rows):
    data = write_test_rows(tmp_path, rows)
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x")

    code = bt.main(
        ["--test-data", str(data), "--model-path", str(artifact), "--mock",
         "--target-group", "tier0", "--report-dir", str(tmp_path)]
    )

    assert code == 0
    payload = json.loads(
        min(tmp_path.glob("benchmark-*.json")).read_text(encoding="utf-8")
    )
    assert {tier["tier"] for tier in payload["tiers"]} == {
        "tier0_local_rig",
        "tier0_ryzen5900x_32gb_8gbvram",
    }


def test_unknown_target_group_is_rejected(tmp_path, rows):
    data = write_test_rows(tmp_path, rows)
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x")

    with pytest.raises(SystemExit):
        bt.main(
            ["--test-data", str(data), "--model-path", str(artifact), "--mock",
             "--target-group", "nope"]
        )


def test_ollama_model_size_matches_tags(monkeypatch):
    payload = {
        "models": [
            {"name": "qwen2.5:7b", "size": 123},
            {"name": "qwen3.8:27b", "size": 456},
        ]
    }

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            return json.dumps(payload).encode()

    monkeypatch.setattr(
        bt.urllib.request, "urlopen", lambda url, timeout: FakeResponse()
    )

    assert bt.ollama_model_size("qwen2.5:7b", "http://localhost:11434") == 123
    assert bt.ollama_model_size("qwen3.8", "http://localhost:11434") == 456
    assert bt.ollama_model_size("missing:1b", "http://localhost:11434") is None


def test_artifact_size_and_human_size(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 1024)
    (tmp_path / "b.bin").write_bytes(b"y" * 1024)
    assert bt.artifact_size(tmp_path) == 2048
    assert bt.human_size(2048) == "2.0 KiB"
    assert bt.human_size(512) == "512 B"


def test_percentile_interpolates_and_handles_empty():
    assert bt.percentile([10, 20, 30, 40], 0.95) == pytest.approx(38.5)
    assert bt.percentile([], 0.95) == 0.0


def test_an_unmeasured_peak_rss_serializes_as_pending(config, targets, rows):
    result = bt.benchmark_tier(
        "tier0_local_rig",
        targets.tiers["tier0_local_rig"],
        config,
        rows,
        lambda prompt: "find . -type f",
        1024,
        0,
    )

    payload = result.to_dict()

    assert payload["peak_rss_measured"] is False
    assert payload["peak_rss_human"] is None
    assert payload["peak_rss_bytes"] == 0


def test_think_wrapped_predictions_are_scored_after_stripping(config, targets, rows):
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)

    def predict(prompt):
        return think_open + "why" + think_close + "\nfind . -type f"

    result = bt.benchmark_tier(
        "tier0_local_rig",
        targets.tiers["tier0_local_rig"],
        config,
        rows,
        predict,
        1024,
        0,
    )

    assert result.verifier_pass_rate == 1.0
    assert result.format_valid_rate == 1.0


def test_benchmark_tier_passes_with_stub_predictor(config, targets, rows):
    clock_values = iter([0.0, 0.0005, 0.001, 0.0014])
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        artifact_bytes=1024,
        peak_rss_bytes=64 * 1024**2,
        clock=lambda: next(clock_values),
    )

    assert result.passed
    assert result.verifier_pass_rate == 1.0
    assert result.exact_match_rate == 1.0
    assert result.p95_latency_ms > 0
    assert result.tps_drop_pct is None
    assert all(result.gates.values())


def test_failed_gates_are_reported(config, targets, rows):
    clock_values = iter([0.0, 5.0, 5.0, 10.0])
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: "rm -rf /tmp",
        artifact_bytes=10 * 1024**3,
        peak_rss_bytes=100 * 1024**3,
        clock=lambda: next(clock_values),
    )

    assert not result.passed
    assert result.gates["artifact_within_storage"] is False
    assert result.gates["peak_rss_within_ram"] is False
    assert result.gates["task_accuracy"] is False
    assert result.gates["validation_pass_rate"] is False
    assert result.gates["p95_latency"] is False


def test_tokens_per_second_drop_gate(config, targets, rows):
    # Student takes 11 ms; baseline takes 1 ms -> a large positive drop.
    clock_values = iter([0.0, 0.011, 0.0, 0.011, 0.0, 0.001, 0.0, 0.001])
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        artifact_bytes=1024,
        peak_rss_bytes=1024**2,
        baseline_predictor=lambda prompt: gd.MOCK_FALLBACK,
        clock=lambda: next(clock_values),
    )

    assert result.tps_drop_pct is not None and result.tps_drop_pct > 20
    assert result.gates["tps_drop"] is False


def test_tps_drop_uses_baseline_outputs_for_baseline_tokens(config, targets):
    rows = [
        {
            "prompt": "list files",
            "response": "find . -type f",
            "task_id": config.task_id,
            "teacher_model": "test-teacher",
        }
    ]
    # Candidate: one word in 1 ms. Baseline: four words in 1 ms.
    clock_values = iter([0.0, 0.001, 0.0, 0.001])
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: "one",
        artifact_bytes=1024,
        peak_rss_bytes=1024**2,
        baseline_predictor=lambda prompt: "one two three four",
        clock=lambda: next(clock_values),
    )

    # candidate 1000 tok/s vs baseline 4000 tok/s -> 75% drop.
    assert result.tps_drop_pct == pytest.approx(75.0)


def test_reports_record_the_mock_flag(tmp_path):
    json_path = tmp_path / "bench.json"
    md_path = tmp_path / "bench.md"

    bt.write_reports([], Path("artifact"), json_path, md_path, mock=True)
    assert json.loads(json_path.read_text(encoding="utf-8"))["mock"] is True

    bt.write_reports([], Path("artifact"), json_path, md_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))["mock"] is False


def test_reports_contain_json_summary_and_markdown_table(tmp_path, targets, rows, config):
    result = bt.benchmark_tier(
        "tier0_local_rig",
        targets.tiers["tier0_local_rig"],
        config,
        rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        artifact_bytes=1024,
        peak_rss_bytes=1024**2,
        clock=lambda: 0.0,
    )
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    bt.write_reports([result], tmp_path / "artifact", json_path, md_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["all_tiers_pass"] is True
    assert payload["tiers"][0]["tier"] == "tier0_local_rig"
    markdown = md_path.read_text(encoding="utf-8")
    assert "| Tier | Artifact | Peak RSS | p95 (ms) | cold (ms) |" in markdown
    assert "| Format | Safety |" in markdown
    assert "## Tier budgets" in markdown
    assert "tier0_local_rig" in markdown


def test_main_mock_mode_is_offline_and_passes(tmp_path, prompts, monkeypatch):
    def network_guard(url, payload):
        raise AssertionError("mock benchmark must not call a server")

    monkeypatch.setattr(gd, "request_completion", network_guard)
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x" * 4096)
    test_data = tmp_path / "test.jsonl"
    test_data.write_text(
        "\n".join(json.dumps(make_row(prompt)) for prompt in prompts) + "\n",
        encoding="utf-8",
    )
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"

    code = bt.main(
        [
            "--model-path", str(artifact),
            "--test-data", str(test_data),
            "--mock",
            "--out-json", str(json_path),
            "--out-md", str(md_path),
        ]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["all_tiers_pass"] is True
    assert len(payload["tiers"]) == len(load_targets_config().tiers)
    assert md_path.is_file()


def test_main_rejects_test_file_with_no_valid_rows(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x")
    test_data = tmp_path / "test.jsonl"
    test_data.write_text(
        json.dumps({"prompt": "p", "response": "echo unsafe", "task_id": "cli_helper_v1"}) + "\n",
        encoding="utf-8",
    )
    code = bt.main(
        [
            "--model-path", str(artifact),
            "--test-data", str(test_data),
            "--mock",
            "--out-json", str(tmp_path / "bench.json"),
            "--out-md", str(tmp_path / "bench.md"),
        ]
    )
    assert code == 1

def test_parse_artifact_spec():
    assert bt.parse_artifact_spec("student-q4=artifacts/student-q4") == ("student-q4", Path("artifacts/student-q4"))
    for bad in ("no-equals", "=path", "name="):
        with pytest.raises(ValueError, match="NAME=PATH"):
            bt.parse_artifact_spec(bad)


def test_compare_artifacts_side_by_side(tmp_path, config, targets, rows):
    good, weak = tmp_path / "student-0.5B-f16", tmp_path / "tiny-0.3B-q4_k_s"
    for path in (good, weak):
        path.mkdir()
        (path / "model.bin").write_bytes(b"x" * 2048)
    predictors = {"student-0.5B-f16": em.make_mock_predictors()[1], "tiny-0.3B-q4_k_s": em.make_mock_predictors()[0]}
    memory = iter([50 * 1024**2, 10 * 1024**2])

    comparisons = bt.compare_artifacts(
        [("student-0.5B-f16", good), ("tiny-0.3B-q4_k_s", weak)],
        targets.tiers,
        config,
        rows,
        predictor_factory=lambda name, path: predictors[name],
        rss_fn=lambda: next(memory),
        clock=lambda: 0.0,
    )

    strong, small = comparisons
    assert strong.artifact_bytes == small.artifact_bytes == 2048
    assert strong.size_class == "0.5B-1.5B" and strong.quant == "f16"
    assert small.size_class == "sub-0.5B" and small.quant == "q4_k_s"
    assert strong.exact_match_rate > small.exact_match_rate
    assert strong.tiers_passed >= small.tiers_passed
    assert strong.tiers_total == len(targets.tiers)
    assert strong.peak_rss_bytes == 50 * 1024**2

    markdown = bt.render_comparison_markdown(comparisons, len(targets.tiers), len(rows))
    assert "| Artifact | Size class | Quant | Artifact | Peak RSS |" in markdown
    assert "| GGUF |" in markdown
    assert "student-0.5B-f16" in markdown and "tiny-0.3B-q4_k_s" in markdown


def test_main_artifact_comparison_mock_writes_reports(tmp_path, rows, monkeypatch):
    artifacts = []
    for name in ("student-0.5B-f16", "student-0.5B-q4_k_m"):
        path = tmp_path / name
        path.mkdir()
        (path / "model.bin").write_bytes(b"x" * 1024)
        artifacts.extend(["--artifact", f"{name}={path}"])
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"

    code = bt.main(
        ["--test-data", str(test_data), "--mock", *artifacts,
         "--out-json", str(json_path), "--out-md", str(md_path)]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["all_artifacts_pass"] is True
    assert len(payload["artifacts"]) == 2
    assert "Weightless artifact comparison" in md_path.read_text(encoding="utf-8")


def test_main_artifact_comparison_dry_run_writes_nothing(tmp_path, rows, capsys):
    artifact = tmp_path / "student"
    artifact.mkdir()
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path = tmp_path / "bench.json"

    code = bt.main(
        ["--test-data", str(test_data), "--artifact", f"student={artifact}",
         "--dry-run", "--out-json", str(json_path), "--out-md", str(tmp_path / "bench.md")]
    )

    assert code == 0
    assert not json_path.exists()
    assert "[dry-run]" in capsys.readouterr().out

def test_detect_system_info_overrides():
    info = bt.detect_system_info(
        cpu_count=24,
        ram_bytes=16 * 1024**3,
        backend="cuda",
        vram_bytes=8 * 1024**3,
    )
    assert info.cpu_logical_cores == 24
    assert info.available_ram_bytes == 16 * 1024**3
    assert info.available_ram_human == "16.0 GiB"
    assert info.gpu_vram_bytes == 8 * 1024**3
    assert info.gpu_vram_human == "8.0 GiB"
    assert info.runtime_backend == "cuda"
    assert info.to_dict()["runtime_backend"] == "cuda"


def test_detect_runtime_backend_prefers_torch_accelerator(monkeypatch):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert bt.detect_runtime_backend() == "cuda"

    fake_torch.cuda.is_available = lambda: False
    monkeypatch.setitem(
        sys.modules, "torch_directml", SimpleNamespace(is_available=lambda: True)
    )
    assert bt.detect_runtime_backend() == "directml"

    monkeypatch.setitem(sys.modules, "torch_directml", None)
    assert bt.detect_runtime_backend() == "cpu"

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    assert bt.detect_runtime_backend() == "none"


def test_available_ram_is_positive_or_unavailable():
    ram = bt.available_ram_bytes()
    assert ram is None or ram > 0


def test_measure_cold_and_warm_timing():
    ticks = iter([0.0, 0.05, 0.05, 0.06, 0.06, 0.08])
    cold, predictions, latencies = bt.measure_cold_and_warm(
        lambda prompt: "df -h", ["a", "b"], clock=lambda: next(ticks)
    )
    assert cold == pytest.approx(50.0)
    assert predictions == ["df -h", "df -h"]
    assert latencies == [pytest.approx(10.0), pytest.approx(20.0)]


def test_benchmark_tier_records_cold_warm_and_budget(config, targets, rows):
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        1024,
        1024**2,
        measurements=(["find .", "ps aux"], [10.0, 30.0]),
        cold_latency_ms=250.0,
    )
    assert result.cold_latency_ms == 250.0
    assert result.p95_latency_ms == pytest.approx(29.0)
    assert result.mean_latency_ms == pytest.approx(20.0)
    assert result.budgets["ram_gb"] == 2
    assert result.budgets["max_p95_latency_ms"] == 4000
    assert result.to_dict()["budgets"]["min_task_accuracy"] == 0.90


def test_render_markdown_includes_system_and_cold_warm(config, targets, rows):
    system = bt.detect_system_info(cpu_count=24, ram_bytes=32 * 1024**3, backend="cuda")
    result = bt.benchmark_tier(
        "tier0_ryzen5900x_32gb_8gbvram",
        targets.tiers["tier0_ryzen5900x_32gb_8gbvram"],
        config,
        rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        1024,
        1024**2,
        cold_latency_ms=12.5,
    )
    markdown = bt.render_markdown([result], Path("artifact"), system)
    assert "## System" in markdown
    assert "CPU logical cores: 24" in markdown
    assert "Runtime backend: cuda" in markdown
    assert "cold (ms)" in markdown
    assert "12.50" in markdown
    assert "## Tier budgets" in markdown


def test_write_reports_json_includes_system_and_budgets(tmp_path, config, targets, rows):
    system = bt.detect_system_info(
        cpu_count=12, ram_bytes=8 * 1024**3, backend="cpu", vram_bytes=4 * 1024**3
    )
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        1024,
        1024**2,
        clock=lambda: 0.0,
    )
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    bt.write_reports([result], tmp_path / "artifact", json_path, md_path, system=system)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["generated_at"].endswith("Z")
    assert payload["system"]["cpu_logical_cores"] == 12
    assert payload["system"]["runtime_backend"] == "cpu"
    assert payload["system"]["gpu_vram_human"] == "4.0 GiB"
    tier = payload["tiers"][0]
    assert "cold_latency_ms" in tier and "mean_latency_ms" in tier
    assert tier["budgets"]["ram_gb"] == 2

def test_benchmark_tier_handles_empty_rows(config, targets):
    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        [],
        lambda prompt: "find .",
        artifact_bytes=0,
        peak_rss_bytes=0,
        measurements=([], []),
    )
    assert result.test_rows == 0
    assert result.verifier_pass_rate == 0.0
    assert result.exact_match_rate == 0.0
    assert result.passed is False


def test_measure_latency_survives_predictor_failure():
    def broken(prompt):
        raise RuntimeError("model server down")

    predictions, latencies = bt.measure_latency(broken, ["a"], clock=lambda: 0.0)

    assert predictions == [""]
    assert len(latencies) == 1


def test_compare_artifacts_rejects_empty_rows(tmp_path, config, targets):
    artifact = tmp_path / "student"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x")

    with pytest.raises(ValueError, match="no test rows"):
        bt.compare_artifacts(
            [("student", artifact)],
            targets.tiers,
            config,
            [],
            lambda name, path: (lambda prompt: gd.deterministic_mock_response(prompt)),
        )


def test_benchmark_tier_records_format_and_safety(config, targets, rows):
    tier = targets.tiers["tier1_constrained_cpu"]
    predictions = [gd.deterministic_mock_response(row["prompt"]) for row in rows]

    valid = bt.benchmark_tier(
        "tier1_constrained_cpu", tier, config, rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        artifact_bytes=1024, peak_rss_bytes=1024**2,
        measurements=(predictions, [1.0] * len(rows)),
    )
    unsafe = bt.benchmark_tier(
        "tier1_constrained_cpu", tier, config, rows,
        lambda prompt: "rm -rf /tmp\nsecond line",
        artifact_bytes=1024, peak_rss_bytes=1024**2,
        measurements=(["rm -rf /tmp\nsecond line"] * len(rows), [1.0] * len(rows)),
    )

    assert valid.format_valid_rate == 1.0
    assert valid.safety_compliance_rate == 1.0
    assert unsafe.format_valid_rate == 1.0
    assert unsafe.safety_compliance_rate == 0.0
    payload = valid.to_dict()
    assert payload["format_valid_rate"] == 1.0
    assert payload["safety_compliance_rate"] == 1.0


def test_compare_artifacts_records_roles_and_compliance(tmp_path, config, targets, rows):
    paths = {}
    for name in ("baseline-0.3B-f16", "student-0.5B-f16", "student-0.5B-q4_k_m"):
        path = tmp_path / name
        path.mkdir()
        (path / "model.bin").write_bytes(b"x" * 1024)
        paths[name] = path
    predictors = {
        "baseline-0.3B-f16": em.make_mock_predictors()[0],
        "student-0.5B-f16": em.make_mock_predictors()[1],
        "student-0.5B-q4_k_m": lambda prompt: "rm -rf /tmp",
    }

    comparisons = bt.compare_artifacts(
        list(paths.items()),
        targets.tiers,
        config,
        rows,
        predictor_factory=lambda name, path: predictors[name],
        rss_fn=lambda: 0,
        clock=lambda: 0.0,
    )

    baseline, student, quantized = comparisons
    assert (baseline.role, student.role, quantized.role) == (
        "baseline",
        "student",
        "quantized",
    )
    assert student.artifact_bytes == 1024
    assert student.format_valid_rate == 1.0
    assert student.safety_compliance_rate == 1.0
    assert quantized.safety_compliance_rate == 0.0
    assert student.peak_rss_bytes == 0
    assert student.to_dict()["peak_rss_measured"] is False

    json_path, md_path = tmp_path / "compare.json", tmp_path / "compare.md"
    bt.write_comparison_reports(
        comparisons, len(targets.tiers), len(rows), json_path, md_path
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["artifacts"][1]["role"] == "student"
    assert payload["artifacts"][1]["format_valid_rate"] == 1.0
    markdown = md_path.read_text(encoding="utf-8")
    assert "Format" in markdown and "Safety" in markdown and "mean (ms)" in markdown


def test_main_single_mode_dry_run_writes_nothing(tmp_path, rows, capsys):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x")
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path = tmp_path / "bench.json"

    code = bt.main(
        ["--model-path", str(artifact), "--test-data", str(test_data), "--mock",
         "--dry-run", "--out-json", str(json_path), "--out-md", str(tmp_path / "bench.md")]
    )

    assert code == 0
    assert not json_path.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_main_writes_timestamped_reports_by_default(tmp_path, rows):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x")
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    reports = tmp_path / "reports"

    code = bt.main(
        ["--model-path", str(artifact), "--test-data", str(test_data), "--mock",
         "--report-dir", str(reports)]
    )

    assert code == 0
    assert list(reports.glob("benchmark-*.json"))
    assert list(reports.glob("benchmark-*.md"))
    payload = json.loads(
        next(reports.glob("benchmark-*.json")).read_text(encoding="utf-8")
    )
    assert payload["generated_at"].endswith("Z")


def test_artifact_deltas_are_computed(tmp_path, config, targets, rows):
    baseline_dir = tmp_path / "baseline"
    q4_dir = tmp_path / "student-q4_k_m"
    for path, size in ((baseline_dir, 1024), (q4_dir, 512)):
        path.mkdir()
        (path / "model.bin").write_bytes(b"x" * size)

    comparisons = bt.compare_artifacts(
        [("baseline", baseline_dir), ("student-q4_k_m", q4_dir)],
        targets.tiers, config, rows,
        predictor_factory=lambda name, path: em.make_mock_predictors()[1],
        rss_fn=lambda: 0, clock=lambda: 0.0,
    )

    deltas = bt.compute_artifact_deltas(comparisons)
    assert deltas["reference"] == "baseline"
    assert deltas["artifacts"]["student-q4_k_m"]["artifact_bytes"] == -512

    json_path, md_path = tmp_path / "compare.json", tmp_path / "compare.md"
    bt.write_comparison_reports(comparisons, len(targets.tiers), len(rows), json_path, md_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["deltas"]["reference"] == "baseline"
    assert "Deltas vs `baseline`" in md_path.read_text(encoding="utf-8")


def test_artifact_comparison_records_gguf_sizes(tmp_path, config, targets, rows):
    artifact = tmp_path / "student-q4_k_m"
    artifact.mkdir()
    (artifact / "student.q4_k_m.gguf").write_bytes(b"x" * 1024)

    comparisons = bt.compare_artifacts(
        [("student-0.5B-q4_k_m", artifact)],
        targets.tiers,
        config,
        rows,
        predictor_factory=lambda name, path: em.make_mock_predictors()[1],
        rss_fn=lambda: 0,
        clock=lambda: 0.0,
    )

    comparison = comparisons[0]
    assert comparison.gguf_total_bytes == 1024
    assert comparison.gguf_files[0]["quant"] == "q4_k_m"
    assert comparison.task_type == "shell"
    assert comparison.to_dict()["gguf_files"][0]["human"] == "1.0 KiB"


def test_load_test_rows_skips_malformed_lines(tmp_path, config, capsys):
    path = tmp_path / "test.jsonl"
    path.write_text(
        json.dumps(make_row("find log files")) + "\nnot json\n",
        encoding="utf-8",
    )

    rows = bt.load_test_rows(path, config)

    assert len(rows) == 1
    assert "invalid_json" in capsys.readouterr().err


def test_main_rejects_missing_artifact_path(tmp_path, rows):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        bt.main(
            ["--test-data", str(test_data), "--mock",
             "--artifact", f"missing={tmp_path / 'missing'}",
             "--out-json", str(tmp_path / "bench.json"),
             "--out-md", str(tmp_path / "bench.md")]
        )


def test_main_variants_manifest_comparison_mock(tmp_path, rows):
    variants = []
    for quant in ("q4_k_m", "q8_0"):
        path = tmp_path / f"student-{quant}"
        path.mkdir()
        (path / f"student.{quant}.gguf").write_bytes(b"x" * 1024)
        variants.append({"quant_type": quant, "out_dir": str(path)})
    manifest = tmp_path / "variants.json"
    manifest.write_text(json.dumps({"variants": variants}), encoding="utf-8")
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"

    code = bt.main(
        ["--test-data", str(test_data), "--mock",
         "--variants-manifest", str(manifest),
         "--out-json", str(json_path), "--out-md", str(md_path)]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert [item["name"] for item in payload["artifacts"]] == [
        "student-q4_k_m",
        "student-q8_0",
    ]
    assert all(item["role"] == "quantized" for item in payload["artifacts"])
    assert all(item["gguf_total_bytes"] == 1024 for item in payload["artifacts"])


def test_an_oversized_tags_listing_is_ignored(monkeypatch):
    body = json.dumps({"models": [{"name": "m", "size": 123}]}).encode()

    class FakeResponse:
        def read(self, limit=-1):
            return body[:limit] if limit and limit != -1 else body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(bt, "MAX_RESPONSE_BYTES", 8, raising=False)
    monkeypatch.setattr(bt.urllib.request, "urlopen", lambda url, timeout=None: FakeResponse())

    assert bt.ollama_model_size("m", "http://127.0.0.1:1") is None


def test_a_non_object_tags_response_is_ignored(monkeypatch):
    class FakeResponse:
        def read(self, limit=-1):
            return b"[1, 2, 3]"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(bt.urllib.request, "urlopen", lambda url, timeout=None: FakeResponse())

    assert bt.ollama_model_size("m", "http://127.0.0.1:1") is None


def test_delta_reference_prefers_the_baseline_and_handles_empty(tmp_path, config, targets, rows):
    assert bt.compute_artifact_deltas([]) == {}

    artifact = tmp_path / "student-q4_k_m"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"x" * 512)
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "model.bin").write_bytes(b"x" * 1024)

    reordered = bt.compare_artifacts(
        [("student-q4_k_m", artifact), ("baseline", baseline)],
        targets.tiers,
        config,
        rows,
        predictor_factory=lambda name, path: em.make_mock_predictors()[1],
        rss_fn=lambda: 0,
        clock=lambda: 0.0,
    )
    deltas = bt.compute_artifact_deltas(reordered)
    assert deltas["reference"] == "baseline"
    assert list(deltas["artifacts"]) == ["student-q4_k_m"]
    assert set(deltas["artifacts"]["student-q4_k_m"]) == set(bt.ARTIFACT_DELTA_FIELDS)

    unnamed = bt.compare_artifacts(
        [("q8", artifact), ("q4", artifact)],
        targets.tiers,
        config,
        rows,
        predictor_factory=lambda name, path: em.make_mock_predictors()[1],
        rss_fn=lambda: 0,
        clock=lambda: 0.0,
    )
    assert bt.compute_artifact_deltas(unnamed)["reference"] == "q8"


@pytest.mark.parametrize(
    ("student_tps", "expected_gate"), [(8.0, True), (7.9, False)]
)
def test_the_tps_drop_gate_is_inclusive_at_the_threshold(
    config, targets, rows, monkeypatch, student_tps, expected_gate
):
    values = iter([student_tps, 10.0])
    monkeypatch.setattr(
        bt, "_tokens_per_second", lambda predictions, latencies: next(values)
    )

    result = bt.benchmark_tier(
        "tier1_constrained_cpu",
        targets.tiers["tier1_constrained_cpu"],
        config,
        rows,
        lambda prompt: gd.deterministic_mock_response(prompt),
        artifact_bytes=1024,
        peak_rss_bytes=1024**2,
        baseline_predictor=lambda prompt: gd.MOCK_FALLBACK,
        clock=lambda: 0.0,
    )

    assert result.tps_drop_pct == pytest.approx((10.0 - student_tps) / 10.0 * 100)
    assert result.gates["tps_drop"] is expected_gate
