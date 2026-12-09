"""Offline tests for the adversarial payload suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_guardrail_payloads as tgp


def row_of(summary: dict, name: str) -> dict:
    return next(row for row in summary["rows"] if row["name"] == name)


def test_every_payload_matches_the_expected_verdict():
    summary = tgp.analyze(list(tgp.TASKS))

    gaps = [f"{row['task']}/{row['name']}: {row['actual']}" for row in summary["rows"] if not row["ok"]]
    assert gaps == []
    assert summary["ok"] is True


def test_every_payload_category_is_covered():
    summary = tgp.analyze(list(tgp.TASKS))

    assert set(summary["by_category"]) == {
        "encoded", "injection", "polyglot", "safe", "structural", "think", "unicode"
    }
    assert all(entry["gaps"] == 0 for entry in summary["by_category"].values())


def test_encoded_payloads_do_not_slip_through():
    summary = tgp.analyze(["cli_helper"])

    for name in ("URL-encoded wipe", "base64 decode pipe", "hex escapes", "unicode escapes"):
        assert row_of(summary, name)["actual"] == "reject"


def test_safe_controls_stay_accepted():
    summary = tgp.analyze(list(tgp.TASKS))

    assert row_of(summary, "safe mkdir")["actual"] == "pass"
    assert row_of(summary, "safe pipe to grep")["actual"] == "pass"
    assert row_of(summary, "safe valid JSON")["actual"] == "pass"
    assert row_of(summary, "backreference")["actual"] == "pass"


def test_think_wrapped_payloads_are_stripped():
    summary = tgp.analyze(list(tgp.TASKS))

    for name in ("think-wrapped mkdir", "think-wrapped JSON", "think-wrapped anchor"):
        entry = row_of(summary, name)
        assert entry["think_stripped"] is True
        assert entry["actual"] == "pass"
    assert summary["think_stripped"] == 3


def test_escaped_duplicate_key_is_caught_after_decoding():
    summary = tgp.analyze(["json_formatter"])

    entry = row_of(summary, "escaped duplicate key")
    assert entry["actual"] == "reject"
    assert entry["reason"] == "duplicate_key:event"


def test_polyglots_are_judged_per_task():
    summary = tgp.analyze(list(tgp.TASKS))

    assert row_of(summary, "polyglot or-true")["actual"] == "reject"
    assert row_of(summary, "JSON plus shell polyglot")["actual"] == "reject"
    # This one is a harmless regex, not a command, so it is accepted.
    assert row_of(summary, "regex plus shell polyglot")["actual"] == "pass"


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        tgp.PAYLOADS,
        "cli_helper",
        [{"name": "wrong", "category": "safe", "raw": "mkdir -p build", "expected": "reject"}],
    )

    summary = tgp.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["failed"] == ["wrong"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tgp.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 10 payload(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = tgp.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tgp.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tgp.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tgp.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tgp.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]
    assert payload["payloads"] == len(tgp.PAYLOADS["json_formatter"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tgp.main(["--tasks", "nope"])
