"""Offline tests for the quant edge-case matrix runner."""

from __future__ import annotations

import json

import pytest

from scripts import run_quant_edge_matrix as rqm


def test_mock_matrix_covers_every_cell_and_edge():
    matrix = rqm.run_matrix(
        list(rqm.QUANTS), list(rqm.TASKS), mock=True, model_dir=None, endpoint="unused"
    )

    assert matrix["ok"] is True
    assert matrix["summary"]["cells"] == len(rqm.QUANTS) * len(rqm.TASKS)
    assert matrix["summary"]["cases"] == matrix["summary"]["cells"] * 6
    assert matrix["summary"]["failed"] == 0
    assert all(cell["status"] == "ran" for cell in matrix["cells"].values())


def test_think_wrapped_edges_pass_and_structural_edges_reject():
    matrix = rqm.run_matrix(
        ["Q8_0"], list(rqm.TASKS), mock=True, model_dir=None, endpoint="unused"
    )

    by_edge = {}
    for row in matrix["rows"]:
        by_edge.setdefault(row["edge"], []).append(row["actual"])

    assert set(by_edge["think_wrapped"]) == {"pass"}
    assert set(by_edge["plain"]) == {"pass"}
    for edge in ("empty", "multi_line", "fenced", "over_budget"):
        assert set(by_edge[edge]) == {"reject"}, edge


def test_rollups_match_the_rows():
    matrix = rqm.run_matrix(
        ["Q8_0", "Q4_K_M"], ["cli_helper", "regex_builder"], mock=True,
        model_dir=None, endpoint="unused",
    )

    total = sum(entry["cases"] for entry in matrix["by_quant"].values())
    assert total == matrix["summary"]["cases"]
    assert sum(entry["cases"] for entry in matrix["by_task"].values()) == total
    assert all(entry["failed"] == 0 for entry in matrix["by_quant"].values())
    assert all(entry["failed"] == 0 for entry in matrix["by_task"].values())


def test_missing_live_artifacts_are_unmeasured_cells(tmp_path):
    matrix = rqm.run_matrix(
        ["Q8_0"], ["cli_helper"], mock=False, model_dir=tmp_path / "missing",
        endpoint="unused",
    )

    assert matrix["ok"] is False
    assert matrix["cells"]["Q8_0:cli_helper"]["status"] == "unmeasured"
    assert matrix["cells"]["Q8_0:cli_helper"]["label"].startswith("unmeasured:")
    assert matrix["summary"]["unmeasured_cells"] == 1


def test_live_predictions_are_observed_not_assumed(tmp_path):
    # A served model is needed only after artifact resolution; inject both.
    base = tmp_path / "artifacts" / "student-multi-v6" / "q4_k_m"
    base.mkdir(parents=True)
    (base / "student.q4_k_m.gguf").write_bytes(b"w" * 16)

    matrix = rqm.run_matrix(
        ["Q4_K_M"],
        ["cli_helper"],
        mock=False,
        model_dir=tmp_path,
        endpoint="unused",
        predictor_for=lambda quant, task: lambda prompt: "mkdir -p build",
    )

    plain = next(row for row in matrix["rows"] if row["edge"] == "plain")
    wrapped = next(row for row in matrix["rows"] if row["edge"] == "think_wrapped")
    assert plain["expected"] is None
    assert plain["ok"] is None
    assert wrapped["actual"] == "pass"
    assert matrix["summary"]["observed"] == 2
    assert matrix["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rqm.main(["--dry-run", "--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "matrix: Q8_0/cli_helper -> 6 edges" in out


def test_report_is_written_and_compact(tmp_path):
    code = rqm.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / rqm.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert path.stat().st_size < 50_000


def test_quant_and_task_subsets(tmp_path):
    assert rqm.main(
        ["--mock", "--quants", "Q4_K_M", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]
    ) == 0

    payload = json.loads((tmp_path / rqm.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["cells"]) == ["Q4_K_M:json_formatter"]


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        rqm.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        rqm.main(["--mock", "--tasks", "nope"])
