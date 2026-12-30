"""Offline tests for the ledger honesty gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_ledger_honesty as glh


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


def test_artifacts_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    ledger = glh.build_ledger(
        model_dir, tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], list(glh.TASKS), mock=False,
    )

    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"
    assert ledger["summary"]["artifacts_verified"] == len(glh.TASKS)


def test_missing_artifacts_are_labelled_and_inventoried(tmp_path):
    ledger = glh.build_ledger(
        tmp_path / "missing", tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert ledger["ok"] is False
    assert ledger["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")
    rows = [item["row"] for item in ledger["placeholders"]["items"]]
    assert "cli_helper:Q8_0" in rows


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    ledger = glh.build_ledger(
        tmp_path / "missing", tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], ["cli_helper"], mock=True,
    )

    assert ledger["mock"] is True
    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert ledger["ok"] is True


def test_gates_are_per_task():
    result = glh.guardrail_rows(["regex_builder"])

    assert set(result) == {"regex_builder"}
    assert result["regex_builder"]["ok"] is True


def test_inventory_collects_all_sources():
    inventory = glh.placeholder_inventory(
        {"cli_helper:Q8_0": {"status": "mock", "label": "unmeasured: mock artifact"}},
        {"mock_reports": ["m.json"], "measured": []},
        ["cli_helper"],
    )

    sources = {item["source"] for item in inventory}
    assert sources == {"artifact", "benchmark", "coverage"}
    # json_formatter, regex_builder, shell_pipeline and sql_query are configured
    # but not audited (alongside identity).
    assert sum(1 for item in inventory if item["source"] == "coverage") == 5


def test_labels_must_use_the_prefix():
    problems = glh.placeholder_problems(
        [
            {"source": "artifact", "row": "a", "label": "unmeasured: gone"},
            {"source": "artifact", "row": "b", "label": "missing"},
        ]
    )

    assert problems == ["artifact:b: label does not start with 'unmeasured:'"]


def test_placeholder_families_are_grouped():
    families = glh.placeholder_families(
        [
            {"label": "unmeasured: mock artifact (no file read)"},
            {"label": "unmeasured: no verified Q8_0 artifact for cli_helper"},
            {"label": "unmeasured: no benchmark entry for Q8_0"},
            {"label": "unmeasured: task x configured but not audited"},
            {"label": "unmeasured: something new"},
        ]
    )

    assert families == {
        "coverage": 1,
        "missing_artifact": 1,
        "missing_benchmark": 1,
        "mock": 1,
        "other": 1,
    }


def test_measured_benchmark_without_verified_artifact_is_a_contradiction():
    problems = glh.contradictions(
        {"cli_helper:Q8_0": {"status": "missing", "label": "unmeasured: gone"}},
        {"measured": [{"quant": "Q8_0", "tier": "tier0_local_rig"}]},
        None,
    )

    assert problems == ["Q8_0: measured benchmarks but no verified artifact"]


def test_site_unmeasured_tier_with_a_measured_report_is_a_contradiction():
    problems = glh.contradictions(
        {},
        {"measured": [{"quant": "Q8_0", "tier": "tier0_local_rig"}]},
        {"tiers": [{"tier": "tier0_local_rig", "measured": False, "p95_latency_ms": None}]},
    )

    assert problems == [
        "tier0_local_rig: site labels it unmeasured but a measured report recorded it"
    ]


def test_consistent_sources_have_no_contradictions():
    problems = glh.contradictions(
        {"cli_helper:Q8_0": {"status": "verified", "bytes": 1, "sha256": "a" * 64}},
        {"measured": [{"quant": "Q8_0", "tier": "tier0_local_rig"}]},
        {"tiers": [{"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0}]},
    )

    assert problems == []


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = glh.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert glh.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / glh.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["placeholders"]["ok"] is True
    assert payload["contradictions"]["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        glh.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        glh.main(["--mock", "--tasks", "nope"])
