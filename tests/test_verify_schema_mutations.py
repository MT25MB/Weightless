"""Offline tests for the schema mutation verifier."""

from __future__ import annotations

import json

import pytest

from scripts import verify_schema_mutations as vsm


def mutation_rows(entry: dict) -> list[dict]:
    return [row for row in entry["details"] if row["class"] != "control"]


def test_every_base_answer_passes_its_gate():
    for task in vsm.TASKS:
        entry = vsm.run_task(task)
        control = next(row for row in entry["details"] if row["name"] == "unmutated base")
        assert control["actual"] == "pass", task


def test_every_mutation_changes_the_payload():
    for task in vsm.TASKS:
        for row in mutation_rows(vsm.run_task(task)):
            assert row["changed"] is True, (task, row["name"])


def test_no_mutation_survives_the_gate():
    for task in vsm.TASKS:
        entry = vsm.run_task(task)
        assert entry["survivors"] == [], (task, entry["survivors"])
        assert entry["ok"] is True


def test_json_single_and_multi_field_mutations_are_rejected():
    rows = mutation_rows(vsm.run_task("json_formatter"))
    single = [row for row in rows if row["class"] == "single_field"]
    multi = [row for row in rows if row["class"] == "multi_field"]

    assert single and all(row["actual"] == "reject" for row in single)
    assert multi and all(row["actual"] == "reject" for row in multi)


def test_think_wrapped_base_strips_and_passes_while_think_only_rejects():
    for task in vsm.TASKS:
        rows = {row["name"]: row for row in vsm.run_task(task)["details"]}
        assert rows["think-wrapped base"]["actual"] == "pass"
        assert rows["think-wrapped base"]["preview"] == vsm.preview(vsm.base_text(task))
        assert rows["think-only"]["actual"] == "reject"


def test_a_surviving_mutation_is_detected(monkeypatch):
    monkeypatch.setitem(
        vsm.MUTATIONS,
        "cli_helper",
        [{"name": "noop", "class": "single_field", "apply": lambda base: base, "expected": "reject"}],
    )

    entry = vsm.run_task("cli_helper")

    assert entry["ok"] is False
    assert entry["survivors"] == ["noop"]


def test_ambiguous_mutations_are_observed_not_judged():
    rows = mutation_rows(vsm.run_task("regex_builder"))
    observed = [row for row in rows if row["expected"] == "any"]

    assert observed
    assert all(row["ok"] is None for row in observed)


def test_by_class_rollups_match_the_rows():
    entry = vsm.run_task("json_formatter")

    for name, counts in entry["by_class"].items():
        class_rows = [row for row in entry["details"] if row["class"] == name]
        assert counts["rows"] == len(class_rows)
        assert counts["rejected"] + counts["accepted"] == len(class_rows)


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vsm.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "json_formatter: " in out


def test_report_is_written_and_compact(tmp_path):
    code = vsm.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / vsm.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(vsm.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert vsm.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / vsm.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        vsm.main(["--tasks", "nope"])
