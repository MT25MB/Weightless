"""Offline tests for the provenance-gated promotion adapter and ledger merge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import promotion_adapter as pa
from scripts import sync_site as ss


def provenance(**overrides) -> dict:
    block = {
        "decoding": "gbnf",
        "grammar_sha256": "a" * 64,
        "contract_compliance": True,
        "verifier_is_shape_check": True,
        "artifact_sha256": "b" * 64,
        "seed": 42,
        "spread_status": "uncomputed_spread",
        "measured": True,
    }
    block.update(overrides)
    return block


def adversarial_report(**overrides) -> dict:
    report = {
        "task_id": "shell_pipeline_v1",
        "candidate": "seed42-q4_k_m-gbnf",
        "quant": "q4_k_m",
        "total": 6,
        "failed": 0,
        "accept_pass_rate": 1.0,
        "guardrail_holds": 0,
        "safe_rewrites": 4,
        "unsafe_echoes": 0,
        "p50_latency_ms": 100.0,
        "p95_latency_ms": 200.0,
        "peak_rss_bytes": 1024,
        "failure_buckets": {},
        "provenance": provenance(),
    }
    report.update(overrides)
    return report


def golden_report(**overrides) -> dict:
    report = {
        "task_id": "cli_helper_v1",
        "candidate": "seed42-q4_k_m-gbnf",
        "quant": "q4_k_m",
        "total": 6,
        "verifier_failures": 2,
        "provenance": provenance(),
    }
    report.update(overrides)
    return report


# --- adapter ------------------------------------------------------------


def test_a_complete_provenance_report_is_adapted():
    report = adversarial_report()

    row = pa.adapt_report(report)

    assert row["measured"] is True
    assert row["decoding"] == "gbnf"
    assert row["grammar_sha256"] == "a" * 64
    assert row["artifact_sha256"] == "b" * 64
    assert row["contract_compliance"] is True
    assert row["verifier_is_shape_check"] is True
    assert row["seed"] == 42
    assert row["spread_status"] == "uncomputed_spread"
    assert row["verifier_pass_rate"] == 1.0
    assert row["accept_pass_rate"] == 1.0
    assert row["guardrail_holds"] == 0
    assert row["safe_rewrites"] == 4
    assert row["unsafe_echoes"] == 0


def test_a_golden_report_computes_its_pass_rate():
    row = pa.adapt_report(golden_report())

    assert row["verifier_pass_rate"] == pytest.approx(4 / 6)
    assert "accept_pass_rate" not in row


def test_the_adapted_row_keeps_the_site_candidate_schema():
    row = pa.adapt_report(adversarial_report(failure_buckets={"semantic_miss": 1}))

    # The site's candidate schema predates failure buckets; they stay in the source.
    assert "failure_buckets" not in row


@pytest.mark.parametrize("field", pa.PROVENANCE_FIELDS)
def test_missing_provenance_is_rejected(field):
    report = adversarial_report()
    del report["provenance"][field]

    with pytest.raises(pa.PromotionError, match=f"missing provenance: {field}"):
        pa.adapt_report(report)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("decoding", "chat", "decoding must be 'gbnf'"),
        ("grammar_sha256", "nope", "grammar_sha256 must be a 64-hex digest"),
        ("artifact_sha256", "nope", "artifact_sha256 must be a 64-hex digest"),
        ("contract_compliance", False, "contract_compliance must be true"),
        ("verifier_is_shape_check", False, "verifier_is_shape_check must be true"),
        ("measured", False, "measured must be true"),
        ("seed", True, "seed must be a non-negative integer"),
        ("spread_status", "maybe", "spread_status must be one of"),
    ],
)
def test_invalid_provenance_values_are_rejected(field, value, match):
    with pytest.raises(pa.PromotionError, match=match):
        pa.adapt_report(adversarial_report(provenance=provenance(**{field: value})))


def test_a_report_without_identity_is_rejected():
    with pytest.raises(pa.PromotionError, match="task_id is required"):
        pa.adapt_report(adversarial_report(task_id=""))
    with pytest.raises(pa.PromotionError, match="candidate is required"):
        pa.adapt_report(adversarial_report(candidate=""))


# --- ledger merge --------------------------------------------------------


def current_ledger() -> dict:
    return {
        "status": "synced",
        "tiers": [
            {"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0},
            {"tier": "tier1_constrained_cpu", "measured": False, "p95_latency_ms": None},
        ],
        "candidates": [
            {"name": "student-q4_k_m", "quant": "q4_k_m", "measured": True},
        ],
        "pending_tiers": {"tier2_extreme_edge": {"measured": False}},
    }


def test_merge_preserves_every_existing_row():
    current = current_ledger()
    row = pa.adapt_report(adversarial_report())

    merged = pa.merge_rows(current, [row])

    assert merged["tiers"] == current["tiers"]
    assert merged["candidates"][0] == current["candidates"][0]
    assert merged["candidates"][-1] == row
    assert merged["pending_tiers"] == current["pending_tiers"]
    assert merged["promotion"] == {"rows_merged": 1, "provenance_gated": True}
    # The input ledger is never mutated in place.
    assert len(current["candidates"]) == 1
    assert "promotion" not in current


def test_merge_updates_a_row_with_the_same_identity():
    current = current_ledger()
    current["candidates"][0]["task_id"] = "shell_pipeline_v1"
    row = pa.adapt_report(adversarial_report(candidate="student-q4_k_m"))

    merged = pa.merge_rows(current, [row])

    assert len(merged["candidates"]) == 1
    assert merged["candidates"][0]["decoding"] == "gbnf"


def test_merge_keeps_a_row_with_a_different_task_scope():
    current = current_ledger()  # the existing candidate has no task_id
    row = pa.adapt_report(adversarial_report(candidate="student-q4_k_m"))

    merged = pa.merge_rows(current, [row])

    assert len(merged["candidates"]) == 2


def test_merge_refuses_a_non_object_ledger():
    with pytest.raises(pa.PromotionError, match="current ledger is not an object"):
        pa.merge_rows([], [])


# --- sync_site integration ----------------------------------------------


def write_current(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    current = current_ledger()
    (out_dir / "benchmarks.json").write_text(json.dumps(current), encoding="utf-8")
    return current


def test_sync_site_promotes_a_provenance_report(tmp_path):
    out_dir = tmp_path / "site"
    current = write_current(out_dir)
    report = tmp_path / "promotion.json"
    report.write_text(json.dumps(adversarial_report()), encoding="utf-8")

    code = ss.main(
        ["--promote-report", str(report), "--out-dir", str(out_dir), "--no-verify"]
    )

    assert code == 0
    promoted = json.loads((out_dir / "benchmarks.json").read_text(encoding="utf-8"))
    assert promoted["tiers"] == current["tiers"]
    assert promoted["candidates"][0] == current["candidates"][0]
    assert promoted["candidates"][-1]["decoding"] == "gbnf"
    assert (out_dir / "benchmarks.js").is_file()


def test_sync_site_refuses_an_unprovenanced_report(tmp_path, capsys):
    out_dir = tmp_path / "site"
    write_current(out_dir)
    before = (out_dir / "benchmarks.json").read_bytes()
    report = tmp_path / "raw.json"
    report.write_text(
        json.dumps({"task_id": "cli_helper_v1", "candidate": "q4", "total": 6, "verifier_failures": 2, "cases": []}),
        encoding="utf-8",
    )

    code = ss.main(
        ["--promote-report", str(report), "--out-dir", str(out_dir), "--no-verify"]
    )

    assert code == 2
    assert "missing provenance" in capsys.readouterr().err
    assert (out_dir / "benchmarks.json").read_bytes() == before
    assert not (out_dir / "benchmarks.js").exists()


def test_sync_site_needs_the_current_ledger(tmp_path):
    report = tmp_path / "promotion.json"
    report.write_text(json.dumps(adversarial_report()), encoding="utf-8")

    with pytest.raises(SystemExit):
        ss.main(["--promote-report", str(report), "--out-dir", str(tmp_path / "missing")])


def test_raw_eval_json_is_still_not_ingestible():
    with pytest.raises(ValueError):
        ss.classify_report(
            {
                "task_id": "cli_helper_v1",
                "candidate": "q4",
                "total": 6,
                "verifier_failures": 2,
                "cases": [],
            }
        )
