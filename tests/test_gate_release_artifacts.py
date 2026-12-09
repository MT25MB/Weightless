"""Offline tests for the release artifact gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_release_artifacts as gra


def gguf_bytes(version: int = 3) -> bytes:
    return b"GGUF" + version.to_bytes(4, "little") + b"payload"


def make_model_dir(root: Path, content: bytes | None = None) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(content if content is not None else gguf_bytes())
    return root


def test_gguf_header_is_read(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf_bytes(2))

    assert gra.read_gguf_header(path) == {"magic": "GGUF", "version": 2}


def test_non_gguf_files_are_rejected(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"not weights at all")

    with pytest.raises(ValueError, match="bad magic"):
        gra.read_gguf_header(path)


def test_a_valid_model_dir_passes_with_versions(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    result = gra.check_release_artifacts(model_dir, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert result["ok"] is True
    assert result["headers"]["cli_helper:Q8_0"] == {"magic": "GGUF", "version": 3}
    assert result["artifacts"]["cli_helper:Q4_K_M"]["sha256"]


def test_wrong_magic_fails_even_with_a_non_empty_file(tmp_path):
    model_dir = make_model_dir(tmp_path / "models", content=b"definitely not gguf")

    result = gra.check_release_artifacts(model_dir, ["Q8_0"], ["cli_helper"], mock=False)

    assert result["ok"] is False
    assert any("bad magic" in problem for problem in result["problems"])


def test_missing_artifacts_are_labelled_unmeasured(tmp_path):
    result = gra.check_release_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=False)

    assert result["ok"] is False
    assert result["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    result = gra.check_release_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=True)

    assert result["ok"] is True
    assert result["mock"] is True
    assert result["headers"] == {}
    assert result["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"


def test_gates_are_filtered_to_requested_tasks():
    result = gra.check_gates(["json_formatter"])

    assert result["ok"] is True
    assert result["cases"] == 3
    assert {row["task"] for row in result["results"]} == {"json_formatter"}


def test_benchmark_placeholder_numbers_fail_the_gate(tmp_path):
    site = tmp_path / "benchmarks.json"
    site.write_text(
        json.dumps(
            {
                "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}],
                "candidates": [],
            }
        ),
        encoding="utf-8",
    )

    assert gra.check_benchmarks(tmp_path / "none", site, mock=False)["ok"] is False


def test_mock_mode_needs_no_files(capsys):
    assert gra.main(["--mock"]) == 0

    assert "release artifacts verified" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    report = tmp_path / "gate.json"

    code = gra.main(["--mock", "--dry-run", "--out-json", str(report)])

    assert code == 0
    assert not report.exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "GGUF magic/version" in out


def test_out_json_is_written(tmp_path):
    report = tmp_path / "gate.json"

    assert gra.main(["--mock", "--out-json", str(report)]) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert set(payload["checks"]) == {"artifacts", "gates", "benchmarks"}


def test_main_fails_without_artifacts(tmp_path, capsys):
    code = gra.main(["--model-dir", str(tmp_path / "missing")])

    assert code == 1
    assert "release artifacts FAILED" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gra.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gra.main(["--mock", "--tasks", "nope"])


def test_release_manifest_checksums_are_compared(tmp_path):
    import hashlib

    model_dir = make_model_dir(tmp_path / "models")
    release = model_dir / "release"
    release.mkdir()
    manifest = release / "quant-manifest-20260101T000000Z.json"
    digest = hashlib.sha256(gguf_bytes()).hexdigest()
    manifest.write_text(
        json.dumps({"artifacts": {"cli_helper:Q8_0": {"sha256": digest}}}), encoding="utf-8"
    )

    matching = gra.check_release_artifacts(model_dir, ["Q8_0"], ["cli_helper"], mock=False)
    assert matching["ok"] is True
    assert matching["manifest_checked"] == 1

    manifest.write_text(
        json.dumps({"artifacts": {"cli_helper:Q8_0": {"sha256": "0" * 64}}}), encoding="utf-8"
    )
    mismatched = gra.check_release_artifacts(model_dir, ["Q8_0"], ["cli_helper"], mock=False)
    assert mismatched["ok"] is False
    assert "sha256 mismatch" in mismatched["problems"][0]
