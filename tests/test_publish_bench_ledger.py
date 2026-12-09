"""Offline tests for the benchmark ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import publish_bench_ledger as pbl


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def benchmark(quant: str, *, mock: bool = False, **tier) -> dict:
    row = {
        "tier": "tier0_local_rig",
        "p95_latency_ms": 776.55,
        "tokens_per_second": 58.6,
        "peak_rss_bytes": 206 * 1024**2,
        **tier,
    }
    return {"mock": mock, "model_path": f"student-{quant}.gguf", "tiers": [row]}


def test_artifacts_are_verified_with_checksums(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    ledger = pbl.build_ledger(
        model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    entry = ledger["artifacts"]["cli_helper:Q8_0"]
    assert entry["status"] == "verified"
    assert entry["sha256"]
    assert ledger["summary"]["artifacts_verified"] == 1


def test_missing_artifacts_are_labelled_unmeasured(tmp_path):
    ledger = pbl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "missing"
    assert ledger["unmeasured"][0]["label"].startswith("unmeasured:")
    assert ledger["ok"] is False


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    ledger = pbl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert ledger["mock"] is True
    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert ledger["ok"] is True


def test_task_checks_are_per_task():
    checks = pbl.task_check_rows(["cli_helper", "regex_builder"])

    assert set(checks) == {"cli_helper", "regex_builder"}
    assert all(entry["ok"] for entry in checks.values())
    assert all(entry["cases"] == 3 for entry in checks.values())


def test_benchmarks_split_measured_mock_and_unlabelled(tmp_path):
    write_json(tmp_path / "q8.json", benchmark("q8_0"))
    write_json(tmp_path / "q4.json", benchmark("q4_k_m"))
    write_json(tmp_path / "mock.json", benchmark("q8_0", mock=True))
    write_json(tmp_path / "old.json", {"model_path": "x", "tiers": [{"tier": "t0"}]})

    result = pbl.collect_benchmarks(tmp_path, ["Q8_0", "Q4_K_M"], mock=False)

    assert {entry["quant"] for entry in result["measured"]} == {"Q8_0", "Q4_K_M"}
    assert result["mock_reports"] == ["mock.json"]
    assert result["unlabelled_reports"] == ["old.json"]
    assert result["warnings"]

    only_q8 = pbl.collect_benchmarks(tmp_path, ["Q8_0"], mock=False)
    assert {entry["quant"] for entry in only_q8["measured"]} == {"Q8_0"}


def test_placeholder_numbers_make_the_ledger_not_ready(tmp_path):
    write_json(
        tmp_path / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )

    ledger = pbl.build_ledger(
        tmp_path / "missing", tmp_path, ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["ok"] is False
    assert any("unmeasured but has p95_latency_ms" in item for item in ledger["benchmarks"]["placeholder_problems"])


def test_markdown_has_every_section(tmp_path):
    ledger = pbl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    markdown = pbl.render_markdown(ledger)

    for heading in ("## Artifacts", "## Task checks", "## Measured benchmark entries", "## Unmeasured placeholders"):
        assert heading in markdown
    assert "unmeasured:" in markdown


def test_write_ledger_writes_json_and_markdown(tmp_path):
    ledger = pbl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    paths = pbl.write_ledger(ledger, tmp_path / "out")

    assert paths["json"].is_file() and paths["markdown"].is_file()
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["mock"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = pbl.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "ledger ready" in out


def test_main_mock_writes_the_ledger(tmp_path):
    assert pbl.main(["--mock", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / pbl.JSON_NAME).read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["summary"]["measured_benchmarks"] == 0
    assert payload["summary"]["mock_reports"] == 1


def test_main_fails_without_artifacts(tmp_path, capsys):
    code = pbl.main(
        ["--model-dir", str(tmp_path / "missing"), "--benchmarks-dir", str(tmp_path / "none"),
         "--output-dir", str(tmp_path / "out")]
    )

    assert code == 1
    assert "ledger NOT ready" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        pbl.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        pbl.main(["--mock", "--tasks", "nope"])
