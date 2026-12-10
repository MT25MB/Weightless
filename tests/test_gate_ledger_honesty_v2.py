"""Offline tests for the ledger honesty gate v2."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_ledger_honesty_v2 as g2


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_artifacts_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    ledger = g2.build_ledger(
        model_dir, tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"
    assert ledger["summary"]["artifacts_verified"] == 1
    # Unaudited tasks are labelled, not failed.
    assert ledger["ok"] is True
    assert any(item["source"] == "coverage" for item in ledger["placeholders"]["items"])


def test_missing_artifacts_are_labelled_and_inventoried(tmp_path):
    ledger = g2.build_ledger(
        tmp_path / "missing", tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], list(g2.TASKS), mock=False,
    )

    assert ledger["ok"] is False
    assert ledger["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")
    rows = [item["row"] for item in ledger["placeholders"]["items"]]
    assert "cli_helper:Q8_0" in rows


def test_mock_run_is_honest_and_labels_everything(tmp_path):
    assert g2.main(["--mock", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / g2.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["placeholders"]["ok"] is True
    site_rows = [item for item in payload["placeholders"]["items"] if item["source"] == "site"]
    assert site_rows == [
        {"source": "site", "row": "site:tier1_constrained_cpu",
         "label": "unmeasured: pending measurement"}
    ]


def test_gates_are_per_task():
    result = g2.guardrail_rows(["cli_helper"])

    assert set(result) == {"cli_helper"}
    assert result["cli_helper"]["ok"] is True


def test_site_rows_are_inventoried_and_normalized(tmp_path):
    site = write_json(
        tmp_path / "site.json",
        {"tiers": [{"tier": "t1", "measured": False, "status": "awaiting hardware"}], "candidates": []},
    )

    items, problems = g2.site_placeholders(site)

    assert items == [{"source": "site", "row": "site:t1", "label": "unmeasured: awaiting hardware"}]
    assert problems == []


def test_site_row_without_a_reason_is_a_problem(tmp_path):
    site = write_json(
        tmp_path / "site.json",
        {"tiers": [{"tier": "t1", "measured": False}], "candidates": []},
    )

    items, problems = g2.site_placeholders(site)

    assert problems == ["site:t1: unmeasured row without a reason label"]
    assert items[0]["label"] == "unmeasured: (no reason)"


def test_an_empty_reason_is_flagged_but_unknown_families_are_grouped():
    items = [
        {"source": "artifact", "row": "a", "label": "unmeasured: "},
        {"source": "artifact", "row": "b", "label": "unmeasured: brand new reason"},
    ]

    assert g2.vocabulary_problems(items) == ["artifact:a: empty unmeasured reason"]
    assert g2.families(items) == {"other": 2}


def test_labels_must_use_the_prefix():
    items = [{"source": "artifact", "row": "a", "label": "unmeasured: x"}, {"source": "site", "row": "b", "label": "pending"}]

    assert g2.label_problems(items) == ["site:b: label does not start with 'unmeasured:'"]


def test_measured_benchmark_without_artifact_is_a_contradiction():
    problems = g2.contradictions(
        {"cli_helper:Q8_0": {"status": "missing", "label": "unmeasured: gone"}},
        {"measured": [{"quant": "Q8_0", "tier": "tier0_local_rig"}]},
        None,
    )

    assert problems == ["Q8_0: measured benchmarks but no verified artifact"]


def test_placeholder_numbers_fail_the_ledger(tmp_path):
    site = write_json(
        tmp_path / "site.json",
        {"tiers": [{"tier": "t1", "measured": False, "status": "pending", "p95_latency_ms": 5.0}], "candidates": []},
    )

    ledger = g2.build_ledger(
        tmp_path / "missing", tmp_path / "none", site, ["Q8_0"], list(g2.TASKS), mock=False
    )

    assert ledger["benchmarks"]["ok"] is False
    assert ledger["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = g2.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        g2.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        g2.main(["--mock", "--tasks", "nope"])
