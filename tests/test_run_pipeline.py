"""End-to-end integration test for the one-command mock pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import bench_targets as bt
from scripts import export_quant as eq
from scripts import generate_data as gd
from scripts import run_pipeline as rp
from scripts import sync_site as ss

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "configs" / "tasks"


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


@pytest.mark.parametrize("task", ["cli_helper", "json_formatter", "regex_builder"])
def test_mock_pipeline_runs_every_task(task, tmp_path):
    work = tmp_path / task

    code = rp.main(
        [
            "--task-config", str(TASKS_DIR / f"{task}.yaml"),
            "--work-dir", str(work),
            "--count", "20",
            "--mock",
        ]
    )

    assert code == 0
    summary = json.loads((work / "pipeline_summary.json").read_text(encoding="utf-8"))
    for stage in (
        "generate", "filter", "split", "checkpoint", "evaluation", "export", "benchmark"
    ):
        assert stage in summary, stage
    assert summary["filter"]["passed"] == summary["generate"]["generated"]
    assert summary["filter"]["passed"] >= 10
    assert summary["benchmark"]["all_tiers_pass"] is True


def test_a_c_work_dir_is_labelled_in_mock(capsys):
    assert rp.check_work_dir(Path(r"C:\temp\weightless"), mock=True) == []
    assert "mock: C: path allowed" in capsys.readouterr().err


def test_the_summary_records_every_stage_in_order(tmp_path):
    work = tmp_path / "pipeline"

    assert rp.main(["--work-dir", str(work), "--count", "10", "--mock"]) == 0

    summary = json.loads((work / "pipeline_summary.json").read_text(encoding="utf-8"))
    stage_keys = [
        key
        for key in summary
        if key
        in {
            "generate", "filter", "split", "checkpoint",
            "evaluation", "export", "benchmark", "report_dir",
        }
    ]
    assert stage_keys == [
        "generate", "filter", "split", "checkpoint",
        "evaluation", "export", "benchmark", "report_dir",
    ]


def test_a_c_work_dir_fails_a_real_run():
    assert rp.check_work_dir(Path(r"C:\temp\weightless"), mock=False)


def test_a_d_work_dir_is_accepted():
    assert rp.check_work_dir(Path(r"D:\Weightless\v0.1.0"), mock=False) == []


def test_a_count_below_ten_is_rejected(tmp_path):
    import pytest

    with pytest.raises(SystemExit) as exc:
        rp.main(["--work-dir", str(tmp_path / "p"), "--count", "9", "--mock"])

    assert exc.value.code == 2
    assert not (tmp_path / "p").exists()


def test_main_stops_before_writing_when_the_work_dir_is_on_c(tmp_path, capsys):
    target = Path(r"C:\temp") / tmp_path.name

    code = rp.main(["--work-dir", str(target), "--count", "10"])

    captured = capsys.readouterr()
    assert code == 1
    assert "routed to C:" in captured.err
    assert not target.exists()


def test_split_rows_boundaries_and_determinism():
    rows = [{"i": i} for i in range(10)]

    train, val, test = rp.split_rows(rows, 42)

    assert (len(train), len(val), len(test)) == (8, 1, 1)
    assert sorted(row["i"] for row in train + val + test) == list(range(10))
    assert rp.split_rows(rows, 42) == (train, val, test)

    with pytest.raises(ValueError, match="at least 10"):
        rp.split_rows(rows[:9], 42)
