"""Offline tests for the pre-push readiness gate."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from scripts import check_push_readiness as cpr


def make_model_dir(root: Path) -> Path:
    """Minimal D:-style artifact layout with tiny fake GGUFs."""
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    for command in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "tests@example.com"],
        ["git", "config", "user.name", "tests"],
    ):
        subprocess.run(command, cwd=repo, check=True, capture_output=True)
    return repo


def test_gate_self_check_passes():
    result = cpr.check_gates()

    assert result["ok"] is True
    assert all(item["ok"] for item in result["results"])


def test_artifacts_fail_when_model_dir_is_missing(tmp_path):
    result = cpr.check_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"])

    assert result["ok"] is False
    assert result["problems"]
    assert result["artifacts"] == {}


def test_artifacts_record_real_checksums(tmp_path):
    model_dir = make_model_dir(tmp_path)

    result = cpr.check_artifacts(model_dir, ["Q8_0", "Q4_K_M"], ["cli_helper", "regex_builder"])

    assert result["ok"] is True
    entry = result["artifacts"]["cli_helper:Q8_0"]
    expected = hashlib.sha256(b"fake-q8_0").hexdigest()
    assert entry["sha256"] == expected
    assert entry["bytes"] == len(b"fake-q8_0")
    # The same GGUF serves every task, so it is hashed once.
    assert result["artifacts"]["regex_builder:Q8_0"]["sha256"] == expected


def test_manifest_mismatch_fails_and_match_passes(tmp_path):
    model_dir = make_model_dir(tmp_path)
    release = model_dir / "release"
    release.mkdir()
    digest = hashlib.sha256(b"fake-q8_0").hexdigest()

    good = release / "quant-manifest-20260101T000000Z.json"
    good.write_text(json.dumps({"artifacts": {"cli_helper:Q8_0": {"sha256": digest}}}), encoding="utf-8")
    assert cpr.check_artifacts(model_dir, ["Q8_0"], ["cli_helper"])["ok"] is True
    assert cpr.check_artifacts(model_dir, ["Q8_0"], ["cli_helper"])["manifest_checked"] == 1

    good.write_text(json.dumps({"artifacts": {"cli_helper:Q8_0": {"sha256": "0" * 64}}}), encoding="utf-8")
    result = cpr.check_artifacts(model_dir, ["Q8_0"], ["cli_helper"])
    assert result["ok"] is False
    assert "sha256 mismatch" in result["problems"][0]


def test_git_heavy_files_are_flagged(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "README.md").write_text("hi", encoding="utf-8")
    (repo / "model.gguf").write_bytes(b"w" * 16)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)

    result = cpr.check_git(repo)

    assert result["ok"] is False
    assert result["files"] == ["model.gguf"]


def test_git_clean_repo_passes(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "README.md").write_text("hi", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)

    assert cpr.check_git(repo)["ok"] is True


def test_workspace_blocks_non_ignored_heavy_files(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "model.safetensors").write_bytes(b"w" * 16)

    result = cpr.check_workspace(repo)

    assert result["ok"] is False
    assert len(result["blocking"]) == 1


def test_workspace_accepts_gitignored_heavy_files(tmp_path):
    repo = make_repo(tmp_path)
    (repo / ".gitignore").write_text("artifacts/\n", encoding="utf-8")
    (repo / "artifacts").mkdir()
    # Several paths exercise the batch git check-ignore call, not just one.
    for name in ("a.gguf", "b.safetensors", "c.pt"):
        (repo / "artifacts" / name).write_bytes(b"w" * 16)

    result = cpr.check_workspace(repo)

    assert result["ok"] is True
    assert len(result["ignored"]) == 3
    assert result["blocking"] == []


def test_nested_task_candidates_are_audited_for_placeholders():
    payload = {
        "tasks": [
            {
                "task_id": "t",
                "candidates": [
                    {"name": "student", "measured": False, "p95_latency_ms": 5.0}
                ],
            }
        ]
    }

    assert cpr.placeholder_problems(payload) == [
        "student: unmeasured but has p95_latency_ms"
    ]


def test_non_object_rows_are_ignored_by_the_placeholder_audit():
    assert cpr.placeholder_problems({"tiers": [1], "candidates": [None]}) == []


def test_the_repo_workspace_has_no_heavy_files():
    repo_root = Path(__file__).resolve().parents[1]

    assert cpr.scan_heavy_files(repo_root) == []


def test_benchmarks_flag_unlabelled_and_placeholder_rows(tmp_path):
    good = {"mock": False, "tiers": [{"tier": "t0", "p95_latency_ms": 1.0}]}
    (tmp_path / "measured.json").write_text(json.dumps(good), encoding="utf-8")
    (tmp_path / "mock.json").write_text(json.dumps({**good, "mock": True}), encoding="utf-8")
    (tmp_path / "unlabelled.json").write_text(json.dumps({"tiers": good["tiers"]}), encoding="utf-8")
    (tmp_path / "placeholder.json").write_text(
        json.dumps(
            {"mock": False, "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}]}
        ),
        encoding="utf-8",
    )

    result = cpr.check_benchmarks(tmp_path)

    assert result["ok"] is False
    assert result["reports"] == 4
    assert any("unlabelled.json" in warning and "label" in warning for warning in result["warnings"])
    assert any("placeholder.json" in problem and "p95_latency_ms" in problem for problem in result["problems"])


def test_benchmarks_clean_reports_pass(tmp_path):
    good = {"mock": False, "tiers": [{"tier": "t0", "p95_latency_ms": 1.0}]}
    (tmp_path / "measured.json").write_text(json.dumps(good), encoding="utf-8")
    (tmp_path / "mock.json").write_text(json.dumps({**good, "mock": True}), encoding="utf-8")

    assert cpr.check_benchmarks(tmp_path)["ok"] is True


def test_pytest_runner_result_is_wrapped(tmp_path):
    passing = SimpleNamespace(returncode=0, stdout="5 passed", stderr="")
    failing = SimpleNamespace(returncode=1, stdout="1 failed", stderr="")

    assert cpr.run_pytest(tmp_path, runner=lambda *a, **k: passing)["ok"] is True
    result = cpr.run_pytest(tmp_path, runner=lambda *a, **k: failing)
    assert result["ok"] is False
    assert result["returncode"] == 1


def test_dry_run_writes_nothing(tmp_path, capsys):
    report = tmp_path / "readiness.json"

    code = cpr.main(["--dry-run", "--out-json", str(report)])

    assert code == 0
    assert not report.exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "pytest: skipped" in out


def test_main_fails_when_artifacts_are_missing(tmp_path, capsys):
    code = cpr.main(
        [
            "--model-dir", str(tmp_path / "missing"),
            "--repo-root", str(tmp_path),
            "--benchmarks-dir", str(tmp_path / "bench"),
        ]
    )

    assert code == 1
    assert "not ready to push" in capsys.readouterr().out


def test_main_passes_and_writes_the_report(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    report = tmp_path / "readiness.json"

    code = cpr.main(
        [
            "--model-dir", str(model_dir),
            "--repo-root", str(repo_root),
            "--benchmarks-dir", str(tmp_path / "bench"),
            "--out-json", str(report),
        ]
    )

    assert code == 0
    assert "ready to push" in capsys.readouterr().out
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert set(payload["checks"]) == {"artifacts", "gates", "git", "workspace", "benchmarks"}
