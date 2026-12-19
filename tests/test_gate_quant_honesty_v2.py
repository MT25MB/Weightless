"""Offline tests for the quant honesty gate v2."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_quant_honesty_v2 as gq2
from scripts.export_quant import human_size


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_report(path: Path, model_path: str, *, mock: bool = False, **tier) -> Path:
    row = {
        "tier": "tier0_local_rig",
        "passed": True,
        "gates": {"latency": True},
        "artifact_bytes": 1024,
        "artifact_human": human_size(1024),
        "peak_rss_bytes": 2048,
        "peak_rss_human": human_size(2048),
        "p95_latency_ms": 10.0,
        "mean_latency_ms": 5.0,
        "tokens_per_second": 1.0,
        **tier,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"mock": mock, "model_path": model_path, "tiers": [row]}),
        encoding="utf-8",
    )
    return path


def test_derived_human_sizes_match():
    assert gq2.derived_problems(
        {"artifact_bytes": 1024, "artifact_human": human_size(1024)}
    ) == []


def test_derived_human_size_mismatch_is_flagged():
    problems = gq2.derived_problems(
        {"peak_rss_bytes": 2048, "peak_rss_human": "999 MiB"}
    )

    assert problems == [
        f"peak_rss_human='999 MiB' does not match 2048 bytes ({human_size(2048)})"
    ]


def test_base_record_invariants_still_apply():
    payload = {
        "mock": False,
        "tiers": [{"tier": "t0", "p95_latency_ms": 1.0, "mean_latency_ms": 2.0}],
    }

    problems = gq2.record_problems_v2("r.json", payload)

    assert any("p95=1.0 is below mean=2.0" in problem for problem in problems)


def test_linkage_present_artifact(tmp_path):
    gguf = tmp_path / "student.q4_k_m.gguf"
    gguf.write_bytes(b"w")
    write_report(tmp_path / "benchmarks" / "q4.json", str(gguf))

    result = gq2.artifact_linkage(
        tmp_path / "benchmarks", ["Q4_K_M"], mock=False
    )

    assert result["ok"] is True
    assert result["rows"][0]["status"] == "present"


def test_linkage_missing_artifact_is_labelled(tmp_path):
    write_report(tmp_path / "benchmarks" / "q4.json", str(tmp_path / "gone.q4_k_m.gguf"))

    result = gq2.artifact_linkage(
        tmp_path / "benchmarks", ["Q4_K_M"], mock=False
    )

    assert result["ok"] is False
    assert result["rows"][0]["label"].startswith("unmeasured:")
    assert "references a missing artifact" in result["problems"][0]


def test_linkage_is_not_checked_in_mock_mode():
    result = gq2.artifact_linkage(Path("unused"), ["Q4_K_M"], mock=True)

    assert result["ok"] is True
    assert result["label"].startswith("unmeasured:")


def test_real_records_are_clean(local_reports):
    if not (gq2.DEFAULT_MODEL_DIR.is_absolute() and gq2.DEFAULT_MODEL_DIR.is_dir()):
        pytest.skip("the D: model store is not available here")
    gate = gq2.build_gate(
        gq2.DEFAULT_MODEL_DIR, gq2.DEFAULT_BENCHMARKS_DIR,
        ["Q8_0", "Q4_K_M"], list(gq2.TASKS), mock=False,
    )

    assert gate["records"]["ok"] is True, gate["records"]["problems"]
    assert gate["linkage"]["ok"] is True, gate["linkage"]["problems"]
    assert gate["ok"] is True


def test_mock_mode_needs_no_files(capsys):
    assert gq2.main(["--mock"]) == 0

    assert "honesty v2 passed" in capsys.readouterr().out


def test_artifacts_are_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    gate = gq2.build_gate(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    assert gate["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gq2.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert gq2.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / gq2.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["schema_version"] == 2
    assert payload["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gq2.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gq2.main(["--mock", "--tasks", "nope"])


def test_a_relative_artifact_path_is_labelled_not_failed(tmp_path):
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "q8.json").write_text(
        json.dumps(
            {
                "mock": False,
                "model_path": "student-q8_0.gguf",
                "tiers": [{"tier": "tier0_local_rig", "artifact_bytes": 1024}],
            }
        ),
        encoding="utf-8",
    )

    result = gq2.artifact_linkage(tmp_path / "benchmarks", ["Q8_0"], mock=False)

    assert result["ok"] is True
    assert result["rows"][0]["status"] == "relative"
    assert result["rows"][0]["label"].startswith("unmeasured:")
