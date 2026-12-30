"""Offline tests for the gatekeeper routing stress runner."""

from __future__ import annotations

import json

import pytest

from scripts import stress_gatekeeper_routing as sgr
from weightless.task_schema import load_task_config


def test_mixed_cases_cover_pass_recover_and_reject():
    summary = sgr.analyze(list(sgr.TASKS))

    assert summary["ok"] is True
    assert summary["cases"] == len(sgr.TASKS) * len(sgr.CASES["cli_helper"])
    for task in sgr.TASKS:
        counts = summary["by_task"][task]
        assert counts["pass"] >= 2
        assert counts["recovered"] >= 2
        assert counts["rejected"] >= 2
        assert counts["failed"] == []


def test_think_blocks_are_stripped_by_the_router():
    case = next(c for c in sgr.CASES["cli_helper"] if c["name"] == "valid first try")

    result = sgr.run_case("cli_helper", case)

    assert result["outcome"] == "pass"
    assert result["answer"] == sgr.VALID_ANSWERS["cli_helper"]
    assert "<think" not in (result["answer"] or "")


def test_recovery_after_a_retry_is_counted():
    case = next(c for c in sgr.CASES["json_formatter"] if c["name"] == "valid after retry")

    result = sgr.run_case("json_formatter", case)

    assert result["outcome"] == "recovered"
    assert result["attempts"] == 2
    assert result["answer"] == sgr.VALID_ANSWERS["json_formatter"]


def test_rejection_after_the_attempt_budget():
    case = next(c for c in sgr.CASES["regex_builder"] if c["name"] == "always invalid")

    result = sgr.run_case("regex_builder", case)

    assert result["outcome"] == "rejected"
    assert result["answer"] is None
    assert "no valid answer" in result["reason"]


def test_boundary_answers_sit_exactly_on_the_budget():
    for task in sgr.TASKS:
        budget = load_task_config(sgr.TASKS_DIR / f"{task}.yaml").validation.max_chars
        assert len(sgr.boundary_answer(task)) == budget


def test_routing_matrix_covers_every_task_and_quant():
    routing = sgr.routing_matrix()

    for task in sgr.TASKS:
        for quant in sgr.QUANTS:
            assert routing[f"{task}:{quant}"] == "ok"
    assert routing["reject:unknown_task"] == "rejected"
    assert routing["reject:Q2_K"] == "rejected"


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = sgr.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "routing matrix 2 quant(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = sgr.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / sgr.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(sgr.TASKS)
    assert payload["routing_ok"] is True
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert sgr.main(["--mock", "--tasks", "cli_helper", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / sgr.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["cli_helper"]
    assert payload["cases"] == len(sgr.CASES["cli_helper"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        sgr.main(["--tasks", "nope"])


def test_scripted_answers_cover_every_task():
    """Every task has scripted valid and invalid answers (no KeyError at import)."""
    for task in sgr.TASKS:
        assert task in sgr.VALID_ANSWERS, f"VALID_ANSWERS missing {task}"
        assert task in sgr.INVALID_ANSWERS, f"INVALID_ANSWERS missing {task}"
