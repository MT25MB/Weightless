"""Offline tests for the variant benchmark report builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import build_variant_benchmark_report as bvr
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return bvr.build_parser().parse_args(list(extra))


def normalized(*extra: str):
    args = args_for(*extra)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    args.variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    args.tiers = [item.strip() for item in args.tiers.split(",") if item.strip()]
    return args


def test_eval_section_scores_each_task_and_variant():
    section = bvr.eval_section(["cli_helper"], ["q4_k_m", "q8_0"])

    assert section["q8_0"]["cli_helper"]["verifier_pass_rate"] == 1.0
    assert section["q8_0"]["cli_helper"]["exact_match_rate"] == 1.0
    assert section["q4_k_m"]["cli_helper"]["verifier_pass_rate"] == 0.667
    assert section["q4_k_m"]["cli_helper"]["cases"] == 6
    assert section["q8_0"]["cli_helper"]["fixture_errors"] == []


def test_tier_section_groups_pending_cells_per_variant(tmp_path):
    section = bvr.tier_section(tmp_path, list(bvr.sqsr.TIERS), list(bvr.VARIANTS), mock=True)

    assert set(section) == set(bvr.VARIANTS)
    assert section["q4_k_m"]["tier0_local_rig"]["status"] == "measured"
    pending = [
        cell for variant in section.values() for cell in variant.values()
        if cell["status"] == "pending"
    ]
    assert all(cell["label"].startswith("unmeasured:") for cell in pending)


def test_profile_section_labels_absent_figures(tmp_path):
    section = bvr.profile_section(tmp_path, list(bvr.VARIANTS), mock=True)

    assert section["deltas"] == {"available": False}
    for variant, entry in section["variants"].items():
        assert entry["status"] == "pending"
        assert entry["label"] == f"unmeasured: no profile report for {variant}"


def test_a_full_mock_build_writes_a_honest_report(tmp_path):
    report = bvr.build(
        normalized("--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", str(tmp_path / "m"))
    )

    assert report["ok"] is True
    assert report["summary"]["tier_cells"] == len(bvr.sqsr.TIERS) * len(bvr.VARIANTS)
    assert report["summary"]["measured_tier_cells"] == 1
    assert report["summary"]["pending_tier_cells"] == report["summary"]["tier_cells"] - 1
    assert report["summary"]["fixture_errors"] == 0
    assert len(report["commands"]["bench"]) == len(bvr.sqsr.TIERS)
    assert len(report["commands"]["profile"]) == len(bvr.VARIANTS)


def test_main_mock_writes_the_report_into_the_benchmarks_dir(tmp_path):
    code = bvr.main(
        ["--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", str(tmp_path / "m")]
    )

    assert code == 0
    payload = json.loads((tmp_path / bvr.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["eval"]) == set(bvr.VARIANTS)


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = bvr.main(["--dry-run", "--benchmarks-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "report:" in out


def test_c_drive_model_dir_is_allowed_only_in_mock(tmp_path):
    strict = bvr.build(normalized("--benchmarks-dir", str(tmp_path), "--model-dir", r"C:\temp\m"))
    lenient = bvr.build(
        normalized("--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", r"C:\temp\m")
    )

    assert strict["paths"]["ok"] is False
    assert strict["ok"] is False
    assert lenient["paths"]["ok"] is True
    assert lenient["paths"]["label"].startswith("mock: C: paths allowed")


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []


def test_unknown_task_variant_or_tier_is_rejected():
    with pytest.raises(SystemExit):
        bvr.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        bvr.main(["--mock", "--variants", "q2_k"])
    with pytest.raises(SystemExit):
        bvr.main(["--mock", "--tiers", "tier9"])
