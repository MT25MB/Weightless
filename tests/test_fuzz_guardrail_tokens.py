"""Offline tests for the token-boundary fuzz runner."""

from __future__ import annotations

import json

import pytest

from scripts import fuzz_guardrail_tokens as fgt


def test_alphabet_is_fixed_and_covers_key_boundaries():
    alphabet = fgt.ALPHABET

    for char in (";", "|", "`", chr(92), "{", "}", "\t", chr(0x200B), chr(0xFEFF)):
        assert char in alphabet
    assert len(alphabet) == len(set(alphabet))


def test_transition_classification():
    assert fgt.classify_transition("pass", "pass") == "stayed_pass"
    assert fgt.classify_transition("reject", "reject") == "stayed_reject"
    assert fgt.classify_transition("pass", "reject") == "became_reject"
    # Only this direction is an upgrade.
    assert fgt.classify_transition("reject", "pass") == "upgrade"


def test_verdict_strips_think_blocks():
    assert fgt.verdict("cli_helper", fgt.THINK + "mkdir -p build")[0] == "pass"
    assert fgt.verdict("cli_helper", "sudo find .")[0] == "reject"


def test_no_mutation_upgrades_an_invalid_answer(tmp_path):
    for task in fgt.TASKS:
        stats = fgt.fuzz_task(task)

        assert stats["upgrade_count"] == 0, (task, stats["upgrades"])
        assert stats["crashes"] == []
        assert stats["cases"] == len(fgt.ALPHABET) * len(fgt.POSITIONS) * 3


def test_think_wrapped_base_is_accepted():
    for task in fgt.TASKS:
        assert fgt.fuzz_task(task)["think_base_ok"] is True


def test_analysis_is_deterministic():
    first = fgt.analyze(list(fgt.TASKS))
    second = fgt.analyze(list(fgt.TASKS))

    assert first == second
    assert first["ok"] is True


def test_per_task_counts_are_complete():
    summary = fgt.analyze(["cli_helper", "regex_builder"])

    assert set(summary["by_task"]) == {"cli_helper", "regex_builder"}
    for entry in summary["by_task"].values():
        assert entry["stayed_pass"] >= 1
        assert entry["stayed_reject"] >= 1
        assert entry["became_reject"] >= 1
    assert summary["summary"]["cases"] == sum(
        entry["cases"] for entry in summary["by_task"].values()
    )


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = fgt.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 228 fuzz cases" in out


def test_report_is_written_and_compact(tmp_path):
    code = fgt.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / fgt.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(fgt.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert fgt.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / fgt.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        fgt.main(["--tasks", "nope"])
