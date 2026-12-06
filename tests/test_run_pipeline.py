"""End-to-end integration test for the one-command mock pipeline."""

from __future__ import annotations

import json

from scripts import bench_targets as bt
from scripts import export_quant as eq
from scripts import generate_data as gd
from scripts import run_pipeline as rp
from scripts import sync_site as ss


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_full_mock_pipeline_produces_all_artifacts(tmp_path, capsys, monkeypatch):
    def network_guard(url, payload):
        raise AssertionError("mock pipeline must not call a server")

    monkeypatch.setattr(gd, "request_completion", network_guard)
    work = tmp_path / "pipeline"

    code = rp.main(
        [
            "--work-dir", str(work),
            "--count", "20",
            "--mock",
            "--base-model", "local-base",
            "--quant-type", "q4_k_m",
        ]
    )
    printed = capsys.readouterr().out

    assert code == 0
    paths = rp.make_paths(work, "q4_k_m")
    expected_files = [
        paths.raw,
        paths.clean,
        paths.rejected,
        paths.train,
        paths.val,
        paths.test,
        paths.checkpoint / "adapter_config.json",
        paths.checkpoint / "model.bin",
        paths.checkpoint / "training_manifest.json",
        paths.eval_json,
        paths.eval_md,
        paths.bench_json,
        paths.bench_md,
        paths.artifact_dir / "manifest.json",
        paths.artifact_dir / "quantize_plan.json",
        paths.summary,
    ]
    for artifact in expected_files:
        assert artifact.is_file(), f"missing artifact: {artifact}"

    assert len(read_jsonl(paths.raw)) == 20
    assert len(read_jsonl(paths.clean)) == 20
    assert len(read_jsonl(paths.train)) == 16
    assert len(read_jsonl(paths.val)) == 2
    assert len(read_jsonl(paths.test)) == 2

    summary = json.loads(paths.summary.read_text(encoding="utf-8"))
    assert summary["generate"]["generated"] == 20
    assert summary["filter"]["passed"] == 20
    assert summary["split"] == {"train": 16, "val": 2, "test": 2}
    assert summary["evaluation"]["student_exact_match_rate"] == 1.0
    assert summary["benchmark"]["all_tiers_pass"] is True
    assert summary["export"]["quantization_status"] == "prepared"

    evaluation = json.loads(paths.eval_json.read_text(encoding="utf-8"))
    assert evaluation["test_rows"] == 2
    assert "Verifier pass" in paths.eval_md.read_text(encoding="utf-8")
    benchmark = json.loads(paths.bench_json.read_text(encoding="utf-8"))
    assert len(benchmark["tiers"]) == 4
    assert "tier0_ryzen5900x_32gb_8gbvram" in paths.bench_md.read_text(encoding="utf-8")

    for stage in range(1, 8):
        assert f"[{stage}/7]" in printed
    assert "pipeline complete" in printed


def test_skip_train_still_produces_downstream_reports(tmp_path, capsys):
    work = tmp_path / "skipped"
    code = rp.main(
        ["--work-dir", str(work), "--count", "10", "--mock", "--skip-train"]
    )
    assert code == 0
    paths = rp.make_paths(work, "q4_k_m")
    assert (paths.checkpoint / "adapter_config.json").is_file()
    summary = json.loads(paths.summary.read_text(encoding="utf-8"))
    assert summary["skip_train"] is True
    assert "SKIPPED" in capsys.readouterr().out


def test_smoke_run_writes_clearly_labelled_site_summary(tmp_path, capsys):
    work = tmp_path / "smoke"

    code = rp.main(["--work-dir", str(work), "--count", "20", "--smoke"])

    assert code == 0
    paths = rp.make_paths(work, "q4_k_m")
    site = json.loads(paths.site_summary.read_text(encoding="utf-8"))
    assert site["status"] == "smoke"
    assert site["measured"] is False
    assert "not model measurements" in site["note"]
    assert len(site["tiers"]) == len(rp.load_targets_config().tiers)
    assert all(tier["measured"] is False for tier in site["tiers"])
    assert all(tier["mock"] is True for tier in site["tiers"])
    assert [candidate["role"] for candidate in site["candidates"]] == [
        "baseline",
        "student",
    ]
    assert site["stages"]["export"]["quantization_status"] == "prepared"
    summary = json.loads(paths.summary.read_text(encoding="utf-8"))
    assert summary["smoke"] is True
    assert summary["mock"] is True
    assert "site summary" in capsys.readouterr().out


def test_smoke_refuses_a_dirty_work_dir(tmp_path, capsys):
    work = tmp_path / "dirty"
    work.mkdir()
    (work / "leftover.txt").write_text("x", encoding="utf-8")

    code = rp.main(["--work-dir", str(work), "--count", "10", "--smoke"])

    assert code == 1
    assert "needs a clean work dir" in capsys.readouterr().err


def test_report_dir_receives_timestamped_reports(tmp_path):
    work = tmp_path / "pipeline"
    reports = tmp_path / "benchmarks"

    code = rp.main(
        ["--work-dir", str(work), "--count", "10", "--mock",
         "--report-dir", str(reports)]
    )

    assert code == 0
    assert list(reports.glob("eval-*.json"))
    assert list(reports.glob("eval-*.md"))
    assert list(reports.glob("benchmark-*.json"))
    assert list(reports.glob("benchmark-*.md"))
    summary = json.loads((work / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert summary["report_dir"] == str(reports)


def test_variant_artifacts_flow_to_the_site(tmp_path, monkeypatch):
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"x" * 128)
    eq.export_variants(checkpoint, tmp_path / "variants", ["q4_k_m", "q8_0"])

    test_data = tmp_path / "test.jsonl"
    test_data.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"list files {index}",
                    "response": "find . -maxdepth 1 -type f",
                    "task_id": "cli_helper_v1",
                    "teacher_model": "local-teacher",
                }
            )
            for index in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"

    assert bt.main(
        [
            "--test-data", str(test_data), "--mock",
            "--variants-manifest", str(tmp_path / "variants" / "variants.json"),
            "--report-dir", str(reports),
        ]
    ) == 0

    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text(
        '<script src="data/benchmarks.js"></script>', encoding="utf-8"
    )
    assert ss.main(["--from-dir", str(reports), "--out-dir", str(site / "data")]) == 0

    data = json.loads((site / "data" / "benchmarks.json").read_text(encoding="utf-8"))
    assert {artifact["name"] for artifact in data["artifacts"]} == {
        "student-q4_k_m",
        "student-q8_0",
    }
    # The comparison came from a mock run, so nothing may surface as measured.
    assert all(artifact["measured"] is False for artifact in data["artifacts"])
    assert all(
        item["measured"] is False
        for item in data["ingestion"]
        if item["kind"] == "benchmark"
    )
