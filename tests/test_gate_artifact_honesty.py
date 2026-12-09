"""Offline tests for the artifact honesty gate."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts import gate_artifact_honesty as gah


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def write_report(path: Path, quant: str, artifact_bytes: int | None, *, mock: bool = False) -> Path:
    tier = {"tier": "tier0_local_rig", "p95_latency_ms": 1.0, "tokens_per_second": 1.0}
    if artifact_bytes is not None:
        tier["artifact_bytes"] = artifact_bytes
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"mock": mock, "model_path": f"student-{quant}.gguf", "tiers": [tier]}),
        encoding="utf-8",
    )
    return path


ARTIFACTS = {
    "cli_helper:Q8_0": {"bytes": 100},
    "cli_helper:Q4_K_M": {"bytes": 200},
}


def test_disk_sizes_group_by_quant():
    assert gah.disk_sizes(ARTIFACTS) == {"Q8_0": {100}, "Q4_K_M": {200}}


def test_matching_newest_report_passes(tmp_path):
    write_report(tmp_path / "q8.json", "q8_0", 100)

    result = gah.attribution_rows(tmp_path, ARTIFACTS, ["Q8_0", "Q4_K_M"])

    assert result["ok"] is True
    assert result["rows"][0]["status"] == "match"
    assert result["checked"] == 1


def test_mislabelled_report_is_caught(tmp_path):
    write_report(tmp_path / "q8.json", "q8_0", 200)  # Q4 size under a Q8 label

    result = gah.attribution_rows(tmp_path, ARTIFACTS, ["Q8_0"])

    assert result["ok"] is False
    assert result["rows"][0]["status"] == "mislabelled"
    assert "labelled Q8_0 but 200 B is ['Q4_K_M']" in result["problems"][0]


def test_unknown_artifact_size_is_caught(tmp_path):
    write_report(tmp_path / "q8.json", "q8_0", 999)

    result = gah.attribution_rows(tmp_path, ARTIFACTS, ["Q8_0"])

    assert result["ok"] is False
    assert result["rows"][0]["status"] == "unknown_size"


def test_only_the_newest_report_per_quant_is_judged(tmp_path):
    old = write_report(tmp_path / "old.json", "q8_0", 200)  # historical mismatch
    new = write_report(tmp_path / "new.json", "q8_0", 100)
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    result = gah.attribution_rows(tmp_path, ARTIFACTS, ["Q8_0"])

    assert result["ok"] is True
    assert result["rows"][0]["report"] == "new.json"
    assert result["historical"] == 1


def test_report_without_artifact_bytes_is_labelled(tmp_path):
    write_report(tmp_path / "q8.json", "q8_0", None)

    result = gah.attribution_rows(tmp_path, ARTIFACTS, ["Q8_0"])

    assert result["rows"][0]["status"] == "unmeasured"
    assert result["rows"][0]["label"] == "unmeasured: report records no artifact_bytes"
    assert result["ok"] is True


def test_mock_reports_are_not_attributed(tmp_path):
    write_report(tmp_path / "mock.json", "q8_0", 999, mock=True)

    assert gah.attribution_rows(tmp_path, ARTIFACTS, ["Q8_0"])["checked"] == 0


def test_mock_attribution_is_labelled_not_checked():
    result = gah.mock_attribution()

    assert result["checked"] == 0
    assert result["label"].startswith("unmeasured:")
    assert result["ok"] is True


def test_artifacts_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    result = gah.check_artifacts(model_dir, ["Q8_0"], ["cli_helper"], mock=False)

    assert result["ok"] is True
    assert result["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_missing_and_mock_artifacts_are_labelled(tmp_path):
    missing = gah.check_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=False)
    mocked = gah.check_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=True)

    assert missing["ok"] is False
    assert missing["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")
    assert mocked["ok"] is True
    assert mocked["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"


def test_gates_are_per_task():
    result = gah.guardrail_rows(["json_formatter"])

    assert set(result) == {"json_formatter"}
    assert result["json_formatter"]["ok"] is True


def test_placeholder_numbers_fail_the_gate(tmp_path):
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps({"tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}], "candidates": []}),
        encoding="utf-8",
    )
    args = gah.build_parser().parse_args(
        [
            "--model-dir", str(tmp_path / "missing"),
            "--benchmarks-dir", str(tmp_path / "none"),
            "--site-data", str(site),
            "--output-dir", str(tmp_path / "out"),
        ]
    )

    summary = gah.gate(args)

    assert summary["placeholders"]["ok"] is False
    assert summary["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gah.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "attribution:" in out


def test_mock_run_writes_the_report(tmp_path):
    output = tmp_path / "out"

    assert gah.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / gah.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["attribution"]["checked"] == 0


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gah.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gah.main(["--mock", "--tasks", "nope"])
