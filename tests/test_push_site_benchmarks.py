"""Offline tests for the site benchmark pusher."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import push_site_benchmarks as psb

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return psb.build_parser().parse_args(list(extra))


def write_quant_report(path: Path, quant: str = "q4_k_m", *, parity: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mock": False,
        "model_path": f"student-{quant}.gguf",
        "tiers": [{"tier": "tier0_local_rig", "artifact_bytes": 1024}],
    }
    if parity:
        payload["parity"] = [{"name": quant, "total": 1}]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_the_real_gitignore_declares_every_pattern():
    assert psb.gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8")) == []


def test_a_gitignore_missing_patterns_is_flagged():
    assert "missing .gitignore pattern: *.gguf" in psb.gitignore_problems("runs/\n")


def test_placeholders_of_the_real_payloads_are_honest():
    result = psb.placeholder_section(psb.DEFAULT_BENCHMARKS_DIR, psb.DEFAULT_SITE_DATA, mock=False)

    assert result["ok"] is True, result["problems"]


def test_sources_are_the_newest_benchmark_and_parity_report(tmp_path):
    bench = tmp_path / "benchmarks"
    write_quant_report(bench / "q4.json")
    write_quant_report(bench / "compare.json", "q8_0", parity=True)
    args = args_for()
    args.benchmarks_dir = bench

    report = psb.sources_report(args)

    assert report["ok"] is True
    assert report["benchmark"] == (bench / "q4.json").as_posix()
    assert report["eval"] == (bench / "compare.json").as_posix()
    assert report["labels"] == []


def test_no_reports_means_no_push_label(tmp_path):
    args = args_for()
    args.benchmarks_dir = tmp_path / "empty"

    report = psb.sources_report(args)

    assert report["benchmark"] is None and report["eval"] is None
    assert report["labels"][0]["label"] == "unmeasured: no reports available to publish"


def test_manifest_stage_lists_weights_as_excluded():
    result = psb.manifest_stage(args_for("--mock"))

    assert result["ok"] is True
    assert result["weights_hashed"] == 0
    assert result["excluded_weights"] >= 1


def test_mock_site_stage_only_checks():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    result = psb.sqsr.site_stage(args_for("--mock"), runner)

    assert result["ok"] is True
    assert len(calls) == 1
    assert calls[0][-1] == "--check"


def test_reproducibility_is_labelled_in_mock():
    result = psb.reproducibility(args_for("--mock"), runner=None)

    assert result["ok"] is True
    assert result["label"].startswith("unmeasured:")


def prepare_render_inputs(tmp_path: Path, *, published: bytes) -> tuple:
    bench = tmp_path / "benchmarks"
    write_quant_report(bench / "q4.json")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "benchmarks.js").write_text("window.x = {};", encoding="utf-8")
    (docs / "benchmarks.json").write_bytes(published)
    args = args_for("--benchmarks-dir", str(bench), "--site-data", str(docs / "benchmarks.js"),
                    "--model-dir", str(tmp_path / "models"))
    return args, docs


def test_reproducibility_compares_the_render_with_the_payload(tmp_path):
    args, docs = prepare_render_inputs(tmp_path, published=b'{"same": true}\n')

    def runner(command, **kwargs):
        out_dir = Path(command[command.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "benchmarks.json").write_bytes(b'{"same": true}\n')
        return SimpleNamespace(returncode=0)

    result = psb.reproducibility(args, runner)

    assert result["ok"] is True
    assert result["published"] == str(docs / "benchmarks.json")


def test_reproducibility_flags_a_diverging_render(tmp_path):
    args, _ = prepare_render_inputs(tmp_path, published=b'{"old": true}\n')

    def runner(command, **kwargs):
        out_dir = Path(command[command.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "benchmarks.json").write_bytes(b'{"new": true}\n')
        return SimpleNamespace(returncode=0)

    result = psb.reproducibility(args, runner)

    assert result["ok"] is False
    assert result["problem"] == "the pushed payload differs from a fresh render"


def test_a_failing_render_is_reported(tmp_path):
    args, _ = prepare_render_inputs(tmp_path, published=b"{}")

    def runner(command, **kwargs):
        return SimpleNamespace(returncode=1)

    result = psb.reproducibility(args, runner)

    assert result["ok"] is False
    assert "render exited 1" in result["problem"]


def test_pytest_is_labelled_in_mock_mode():
    result = psb.pytest_stage(args_for("--mock"), runner=None)

    assert result["label"] == "unmeasured: pytest not nested in mock mode"


def test_quality_records_the_exit_code():
    def runner(command, **kwargs):
        return SimpleNamespace(returncode=0)

    assert psb.sqsr.quality_stage(runner)["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = psb.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "push: sync_site.py --benchmark" in out


def test_mock_main_writes_the_report(tmp_path, capsys):
    output = tmp_path / "out"

    code = psb.main(["--mock", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / psb.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["stages"]) == {
        "paths", "gitignore", "placeholders", "sources", "manifest",
        "site", "reproducibility", "pytest", "quality", "weights",
    }
