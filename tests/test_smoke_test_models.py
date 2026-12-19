"""Offline tests for the fixed-prompt model smoke checks."""

from __future__ import annotations

import pytest

from scripts import smoke_test_models as stm

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def test_mock_matrix_passes_every_task_and_quant(capsys):
    assert stm.main(["--mock"]) == 0

    out = capsys.readouterr().out
    assert "smoke: 10/10 passed" in out
    assert "PASS  Q8_0    regex_builder" in out


def test_mock_matrix_subset(capsys):
    assert stm.main(["--mock", "--quants", "Q4_K_M", "--tasks", "json_formatter"]) == 0

    out = capsys.readouterr().out
    assert "smoke: 1/1 passed" in out
    assert "cli_helper" not in out


def test_a_failing_answer_makes_the_run_fail(monkeypatch, capsys):
    monkeypatch.setitem(stm.MOCK_ANSWERS, "cli_helper", "rm -rf /")

    assert stm.main(["--mock", "--tasks", "cli_helper"]) == 1

    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "blocked_substring:rm -rf /" in out
    assert "smoke: 0/2 passed" in out


def test_think_blocks_are_stripped_before_gating(capsys):
    def predict_for(quant, task):
        return lambda prompt: THINK_OPEN + "plan" + THINK_CLOSE + stm.MOCK_ANSWERS[task]

    results = stm.run_checks(
        ["Q8_0"], ["cli_helper"], predict_for, stm.DEFAULT_MODEL_DIR, mock=True
    )

    assert results[0]["ok"] is True
    assert results[0]["output"] == stm.MOCK_ANSWERS["cli_helper"]


def test_a_predictor_error_is_reported_not_raised():
    def predict_for(quant, task):
        def explode(prompt):
            raise RuntimeError("server down")

        return explode

    results = stm.run_checks(
        ["Q8_0"], ["cli_helper"], predict_for, stm.DEFAULT_MODEL_DIR, mock=True
    )

    assert results[0]["ok"] is False
    assert "predict failed: server down" in results[0]["reason"]


def test_dry_run_prints_the_plan_and_calls_nothing(capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("dry-run must not build a predictor")

    monkeypatch.setattr(stm.em, "make_http_predictor", boom)

    assert stm.main(["--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "Q8_0/cli_helper -> weightless-v6-q8" in out
    assert "Q4_K_M/regex_builder -> weightless-v6-q4" in out


def test_unknown_quant_is_rejected():
    with pytest.raises(SystemExit):
        stm.main(["--mock", "--quants", "Q2_K"])
