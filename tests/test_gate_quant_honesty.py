"""Offline tests for the quant honesty gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_quant_honesty as gqh

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def model_card_table(*rows: str) -> str:
    body = "\n".join(rows)
    return (
        "| Tier | RAM ceiling | Runtime / quantization | Accuracy gate | p95 gate |\n"
        "| --- | --- | --- | --- | --- |\n"
        f"{body}\n"
    )


def targets_yaml(tier: str = "tier0_local_rig", accuracy: float = 0.95, p95: int = 1500) -> str:
    return (
        "tiers:\n"
        f"  {tier}:\n"
        "    benchmark_thresholds:\n"
        f"      min_task_accuracy: {accuracy}\n"
        f"      max_p95_latency_ms: {p95}\n"
    )


def test_documented_tier_gates_are_parsed_from_the_table(tmp_path):
    card = write(
        tmp_path / "MODEL_CARD.md",
        model_card_table(
            "| `tier0_local_rig` | 32 GB + 8 GB VRAM | ollama / q4_k_m | 0.95 | 1500 ms |",
            "| `tier1_constrained_cpu` | 2 GB | llama.cpp / q4_k_s | 0.90 | 4000 ms |",
        ),
    )

    assert gqh.documented_tier_gates(card) == {
        "tier0_local_rig": {"accuracy": 0.95, "p95_ms": 1500.0},
        "tier1_constrained_cpu": {"accuracy": 0.9, "p95_ms": 4000.0},
    }


def test_configured_tier_gates_are_parsed_from_targets(tmp_path):
    path = write(tmp_path / "targets.yaml", targets_yaml())

    assert gqh.configured_tier_gates(path) == {
        "tier0_local_rig": {"accuracy": 0.95, "p95_ms": 1500.0}
    }


def test_matching_tier_gates_pass():
    gates = {"tier0_local_rig": {"accuracy": 0.95, "p95_ms": 1500.0}}

    result = gqh.compare_tier_gates(gates, dict(gates))

    assert result["ok"] is True
    assert result["problems"] == []
    assert result["rows"][0]["ok"] is True


def test_mismatched_tier_gates_are_reported():
    documented = {"tier0_local_rig": {"accuracy": 0.95, "p95_ms": 1500.0}}
    configured = {"tier0_local_rig": {"accuracy": 0.9, "p95_ms": 1500.0}}

    result = gqh.compare_tier_gates(documented, configured)

    assert result["ok"] is False
    assert "tier0_local_rig" in result["problems"][0]


def test_unconfigured_and_undocumented_tiers_are_labelled_not_failed():
    documented = {"tier_extra": {"accuracy": 0.8, "p95_ms": 2000.0}}
    configured = {"tier0_local_rig": {"accuracy": 0.95, "p95_ms": 1500.0}}

    result = gqh.compare_tier_gates(documented, configured)

    assert result["ok"] is True
    labels = [row["label"] for row in result["rows"] if row["label"]]
    assert "unmeasured: tier_extra is not a configured tier" in labels
    assert "unmeasured: tier0_local_rig is configured but not documented" in labels


def test_surface_figures_must_agree():
    agreeing = {
        "README.md": {"p95_latency_ms": 776.6, "tokens_per_second": 58.6, "peak_rss_mib": 206},
        "site": {"p95_latency_ms": 776.55, "tokens_per_second": 58.62, "peak_rss_mib": 206},
    }
    disagreeing = {
        "README.md": {"p95_latency_ms": 776.6, "tokens_per_second": 58.6, "peak_rss_mib": 206},
        "site": {"p95_latency_ms": 900.0, "tokens_per_second": 58.62, "peak_rss_mib": 206},
    }

    assert gqh.compare_surfaces(agreeing)["ok"] is True
    result = gqh.compare_surfaces(disagreeing)
    assert result["ok"] is False
    assert "README.md" in result["problems"][0]


def test_the_real_model_card_matches_the_real_targets():
    documented = gqh.documented_tier_gates(REPO_ROOT / "MODEL_CARD.md")
    configured = gqh.configured_tier_gates(REPO_ROOT / "configs" / "targets.yaml")

    assert documented
    assert gqh.compare_tier_gates(documented, configured)["ok"] is True


def test_the_real_readme_and_site_agree():
    figures = gqh.surface_figures(
        REPO_ROOT / "README.md", REPO_ROOT / "docs" / "data" / "benchmarks.json"
    )

    assert set(figures) == {"README.md", "site"}
    assert gqh.compare_surfaces(figures)["ok"] is True


def test_mock_verification_passes(tmp_path):
    summary = gqh.verify(
        tmp_path / "missing", tmp_path / "none", tmp_path / "r.md",
        tmp_path / "m.md", tmp_path / "s.json", tmp_path / "t.yaml",
        ["Q8_0"], ["cli_helper"], mock=True,
    )

    assert summary["mock"] is True
    assert summary["surfaces"]["ok"] is True
    assert summary["tier_gates"]["ok"] is True
    assert summary["ok"] is True


def test_placeholder_numbers_fail_the_gate(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    site = write(
        tmp_path / "site.json",
        json.dumps({"tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}], "candidates": []}),
    )

    summary = gqh.verify(
        model_dir, tmp_path / "none", tmp_path / "r.md", tmp_path / "m.md",
        site, tmp_path / "t.yaml", ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert summary["placeholders"]["ok"] is False
    assert summary["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gqh.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "surfaces:" in out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert gqh.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / gqh.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload) >= {"artifacts", "gates", "surfaces", "tier_gates", "placeholders"}


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gqh.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gqh.main(["--mock", "--tasks", "nope"])


def write_report(directory: Path, name: str, **tier) -> Path:
    row = {
        "tier": "tier0_local_rig",
        "pass": True,
        "p95_latency_ms": 10.0,
        "mean_latency_ms": 5.0,
        "tokens_per_second": 1.0,
        "peak_rss_bytes": 1024,
        "artifact_bytes": 1024,
        **tier,
    }
    payload = {
        "generated_at": "2026-12-09T00:00:00Z",
        "mock": False,
        "model_path": "student-q4_k_m.gguf",
        "system": {"cpu": "test"},
        "all_tiers_pass": True,
        "tiers": [row],
    }
    return write(directory / name, json.dumps(payload))


def verify_with(tmp_path: Path, reports: dict[str, dict] | None = None) -> dict:
    bench = tmp_path / "benchmarks"
    for name, payload in (reports or {}).items():
        write(bench / name, json.dumps(payload))
    return gqh.verify(
        make_model_dir(tmp_path / "models"),
        bench,
        tmp_path / "r.md",
        tmp_path / "m.md",
        tmp_path / "s.json",
        tmp_path / "t.yaml",
        ["Q8_0"],
        ["cli_helper"],
        mock=False,
    )


def test_the_canonical_gate_has_every_section(tmp_path):
    summary = verify_with(tmp_path)

    assert set(summary) >= {
        "artifacts", "gates", "surfaces", "tier_gates", "placeholders",
        "records", "metadata", "plausibility", "identity", "arithmetic", "linkage",
        "checks", "failed_checks",
    }
    assert summary["ok"] is True
    assert summary["failed_checks"] == []


def test_an_implausible_metric_fails_plausibility(tmp_path):
    write_report(tmp_path / "benchmarks", "zero.json", p95_latency_ms=0)

    summary = gqh.verify(
        make_model_dir(tmp_path / "models"), tmp_path / "benchmarks",
        tmp_path / "r.md", tmp_path / "m.md", tmp_path / "s.json", tmp_path / "t.yaml",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert "plausibility" in summary["failed_checks"]
    assert summary["ok"] is False


def test_unreproducible_metadata_fails_the_gate(tmp_path):
    write_report(tmp_path / "benchmarks", "nometa.json")
    path = tmp_path / "benchmarks" / "nometa.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["system"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    summary = gqh.verify(
        make_model_dir(tmp_path / "models"), tmp_path / "benchmarks",
        tmp_path / "r.md", tmp_path / "m.md", tmp_path / "s.json", tmp_path / "t.yaml",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert "metadata" in summary["failed_checks"]


def test_a_fabricated_rate_fails_arithmetic(tmp_path):
    write_report(
        tmp_path / "benchmarks", "rates.json",
        total=10, verifier_pass=2, verifier_pass_rate=0.9,
    )

    summary = gqh.verify(
        make_model_dir(tmp_path / "models"), tmp_path / "benchmarks",
        tmp_path / "r.md", tmp_path / "m.md", tmp_path / "s.json", tmp_path / "t.yaml",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert "arithmetic" in summary["failed_checks"]


def test_an_unnamed_report_fails_identity(tmp_path):
    write_report(tmp_path / "benchmarks", "unnamed.json")
    path = tmp_path / "benchmarks" / "unnamed.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["model_path"] = " "
    path.write_text(json.dumps(payload), encoding="utf-8")

    summary = gqh.verify(
        make_model_dir(tmp_path / "models"), tmp_path / "benchmarks",
        tmp_path / "r.md", tmp_path / "m.md", tmp_path / "s.json", tmp_path / "t.yaml",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert "identity" in summary["failed_checks"]


def test_a_record_inconsistency_fails_records(tmp_path):
    write_report(tmp_path / "benchmarks", "mean.json", p95_latency_ms=1.0, mean_latency_ms=2.0)

    summary = gqh.verify(
        make_model_dir(tmp_path / "models"), tmp_path / "benchmarks",
        tmp_path / "r.md", tmp_path / "m.md", tmp_path / "s.json", tmp_path / "t.yaml",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert "records" in summary["failed_checks"]
