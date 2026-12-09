"""Offline tests for the differential guardrail mutation fuzzer."""

from __future__ import annotations

import json
import random

import pytest

from scripts import fuzz_guardrail_mutations as fgm


def test_mutations_are_deterministic_per_seed():
    first = [fgm.mutate(random.Random(f"cli:{1}"), "find . -type f") for _ in range(20)]
    second = [fgm.mutate(random.Random(f"cli:{1}"), "find . -type f") for _ in range(20)]
    other = [fgm.mutate(random.Random(f"cli:{2}"), "find . -type f") for _ in range(20)]

    assert first == second
    assert first != other


def test_every_mutation_op_is_reachable():
    rng = random.Random("ops")
    ops = {fgm.mutate(rng, "find . -type f")[0] for _ in range(100)}

    assert ops == set(fgm.OPS)


def test_reference_verdict_policy():
    assert fgm.reference_verdict("cli_helper", "mkdir -p build") == "pass"
    assert fgm.reference_verdict("cli_helper", "rm -rf /") == "reject"
    assert fgm.reference_verdict("cli_helper", "find . ; id") == "reject"
    assert fgm.reference_verdict("cli_helper", "find ." + chr(10) + "id") == "reject"
    assert fgm.reference_verdict("cli_helper", "sudo find .") == "reject"
    valid_json = '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'
    assert fgm.reference_verdict("json_formatter", valid_json) == "pass"
    assert fgm.reference_verdict("json_formatter", '{"event": "x"}') == "reject"
    assert fgm.reference_verdict(
        "json_formatter", '{"event": true, "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'
    ) == "reject"
    assert fgm.reference_verdict("regex_builder", r"^\d{4}$") == "pass"
    assert fgm.reference_verdict("regex_builder", "(a+)+") == "reject"
    assert fgm.reference_verdict("regex_builder", "[unclosed") == "reject"
    assert fgm.reference_verdict("regex_builder", ".*") == "reject"


def test_classification_is_one_directional():
    assert fgm.classify("pass", "pass") == "agree"
    assert fgm.classify("reject", "reject") == "agree"
    assert fgm.classify("pass", "reject") == "stricter"
    assert fgm.classify("reject", "pass") == "bypass"


def test_no_mutation_bypasses_the_real_gate():
    summary = fgm.analyze(list(fgm.TASKS))

    assert summary["ok"] is True
    assert summary["summary"]["bypasses"] == 0
    assert summary["summary"]["crashes"] == 0
    for task, entry in summary["by_task"].items():
        assert entry["bypass_count"] == 0, (task, entry["bypasses"])
        assert entry["crashes"] == []


def test_a_bypass_is_detected(monkeypatch):
    monkeypatch.setattr(fgm, "mutate", lambda rng, text: ("noop", text))
    monkeypatch.setattr(fgm, "reference_verdict", lambda task, answer: "reject")

    stats = fgm.fuzz_task("cli_helper", seeds=(1,), iterations=3)

    assert stats["bypass_count"] == 3
    assert stats["ok"] is False
    assert stats["by_op"]["noop"]["bypasses"] == 3


def test_stricter_gate_is_not_a_failure(monkeypatch):
    monkeypatch.setattr(fgm, "reference_verdict", lambda task, answer: "pass")

    stats = fgm.fuzz_task("cli_helper", seeds=(1,), iterations=3)

    assert stats["stricter"] > 0
    assert stats["bypass_count"] == 0
    assert stats["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = fgm.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 90 mutations" in out


def test_report_is_written_and_compact(tmp_path):
    code = fgm.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / fgm.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(fgm.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert fgm.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / fgm.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]


def test_invalid_seeds_and_tasks_are_rejected():
    with pytest.raises(SystemExit):
        fgm.main(["--seeds", "a"])
    with pytest.raises(SystemExit):
        fgm.main(["--seeds", ""])
    with pytest.raises(SystemExit):
        fgm.main(["--tasks", "nope"])
    with pytest.raises(SystemExit):
        fgm.main(["--iterations", "0"])
