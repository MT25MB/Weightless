"""Schema and honesty checks over the local benchmark reports.

The reports are gitignored working data, so these tests skip on a fresh
clone via the `local_reports` fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_push_readiness import MEASUREMENT_FIELDS

LEGACY_DIR = "legacy-unverified"


def reject_constant(value: str):
    raise ValueError(f"non-standard JSON constant: {value}")


@pytest.fixture
def reports(local_reports: Path) -> list[Path]:
    return sorted(local_reports.rglob("*.json"))


def rows_of(payload: dict) -> list[dict]:
    rows = list(payload.get("tiers") or []) + list(payload.get("candidates") or [])
    for task in payload.get("tasks") or []:
        if isinstance(task, dict):
            rows.extend(task.get("candidates") or [])
    return [row for row in rows if isinstance(row, dict)]


def test_every_report_is_strict_json(reports):
    assert reports
    for path in reports:
        payload = json.loads(
            path.read_text(encoding="utf-8-sig"), parse_constant=reject_constant
        )
        assert isinstance(payload, dict), path


def test_unmeasured_rows_carry_no_measurement_numbers(reports):
    problems = []
    for path in reports:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        for row in rows_of(payload):
            if row.get("measured") is not False:
                continue
            label = row.get("tier") or row.get("name") or "unnamed"
            problems.extend(
                f"{path.name}: {label} unmeasured but has {field}"
                for field in MEASUREMENT_FIELDS
                if row.get(field) is not None
            )

    assert problems == []


def test_current_reports_resolve_models_on_d(reports):
    # legacy-unverified holds historical reports that name C: temp paths;
    # no current report may do the same.
    offenders = [
        f"{path}: {payload.get('model_path')}"
        for path in reports
        if LEGACY_DIR not in path.parts
        for payload in [json.loads(path.read_text(encoding="utf-8-sig"))]
        if str(payload.get("model_path") or "").startswith("C:")
    ]

    assert offenders == []
