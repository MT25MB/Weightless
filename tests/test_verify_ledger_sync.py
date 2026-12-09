"""Offline tests for the ledger sync verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import verify_ledger_sync as vls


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


def benchmark(quant: str) -> dict:
    return {
        "mock": False,
        "model_path": f"student-{quant}.gguf",
        "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024}],
    }


def snapshot_with(**overrides) -> dict:
    base = {
        "artifacts": {},
        "gates": {},
        "benchmarks": {"measured": [], "placeholder_problems": []},
        "unmeasured": [],
        "ok": True,
    }
    base.update(overrides)
    return base


def checks(result: dict) -> dict[str, dict]:
    return {entry["check"]: entry for entry in result["checks"]}


def test_a_deterministic_ledger_passes_every_check(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0"))

    result = vls.verify_sync(
        lambda: vls.build_snapshot(model_dir, bench, ["Q8_0"], ["cli_helper"], mock=False)
    )

    assert result["ok"] is True
    assert all(entry["ok"] for entry in result["checks"])
    assert result["snapshot"]["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_a_nondeterministic_builder_is_caught():
    counter = {"value": 0}

    def build() -> dict:
        counter["value"] += 1
        return snapshot_with(ok=True, run=counter["value"])

    result = vls.verify_sync(build)

    assert checks(result)["deterministic"]["ok"] is False
    assert result["ok"] is False


def test_a_non_serializable_snapshot_is_caught(tmp_path):
    result = vls.verify_sync(lambda: snapshot_with(path=tmp_path))

    assert checks(result)["json_serializable"]["ok"] is False
    assert "round_trip" not in checks(result)


def test_label_problems_are_detected():
    bad = snapshot_with(
        artifacts={
            "a:Q8_0": {"status": "missing"},
            "b:Q8_0": {"status": "mock", "label": "unmeasured: mock", "bytes": 10},
            "c:Q8_0": {"status": "verified", "bytes": 1, "sha256": "short"},
        },
        unmeasured=[{"row": "x", "label": "not a label"}],
        benchmarks={"measured": [{"report": "r.json", "p95_latency_ms": None}], "placeholder_problems": []},
    )

    problems = vls.label_problems(bad)

    assert any("a:Q8_0: missing row without an unmeasured label" in p for p in problems)
    assert any("b:Q8_0: unmeasured row carries numbers" in p for p in problems)
    assert any("c:Q8_0: verified without bytes or SHA-256" in p for p in problems)
    assert any("unmeasured entry x: bad label" in p for p in problems)
    assert any("benchmark r.json: measured without figures" in p for p in problems)


def test_section_consistency_is_checked():
    lying = snapshot_with(ok=True, artifacts={"a:Q8_0": {"status": "missing", "label": "unmeasured: gone"}})

    problems = vls.section_problems(lying)

    assert problems == ["ok: recorded True, sections say False"]


def test_missing_artifacts_are_labelled_and_honest(tmp_path):
    result = vls.verify_sync(
        lambda: vls.build_snapshot(tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)
    )

    snapshot = result["snapshot"]
    assert snapshot["ok"] is False
    assert snapshot["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")
    # An honest "not ok" ledger still passes the sync checks.
    assert vls.label_problems(snapshot) == []
    assert vls.section_problems(snapshot) == []


def test_mock_artifacts_are_labelled(tmp_path):
    result = vls.verify_sync(
        lambda: vls.build_snapshot(tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True)
    )

    entry = result["snapshot"]["artifacts"]["cli_helper:Q8_0"]
    assert entry["status"] == "mock"
    assert entry["label"].startswith("unmeasured:")
    assert result["snapshot"]["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vls.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "PASS  deterministic" in out
    assert "snapshot:" not in out
    assert "ledger sync verified" in out


def test_the_written_snapshot_round_trips(tmp_path):
    output = tmp_path / "out"

    assert vls.main(["--mock", "--output-dir", str(output)]) == 0

    path = output / vls.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert vls.file_round_trip(path, payload)["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        vls.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        vls.main(["--mock", "--tasks", "nope"])
