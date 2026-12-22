"""Offline tests for the dry-run subcommand CLI wrapper.

The wl-dry PowerShell wrapper itself is smoke-tested in tests/test_powershell.py.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

from scripts import weightless_cli as wc


def fake_run(
    monkeypatch, code: int = 0, codes: list[int] | None = None
) -> list[list[str]]:
    """Record subprocess calls instead of running anything."""
    calls: list[list[str]] = []
    sequence = list(codes) if codes is not None else [code]

    def run(command, check=False):
        calls.append(list(command))
        return subprocess.CompletedProcess(
            command, sequence[min(len(calls) - 1, len(sequence) - 1)]
        )

    monkeypatch.setattr(wc.subprocess, "run", run)
    return calls


def ledger_digests() -> tuple[str, str]:
    json_path = wc.REPO_ROOT / "docs" / "data" / "benchmarks.json"
    js_path = wc.REPO_ROOT / "docs" / "data" / "benchmarks.js"
    return (
        hashlib.sha256(json_path.read_bytes()).hexdigest(),
        hashlib.sha256(js_path.read_bytes()).hexdigest(),
    )


def watched_digest() -> list[tuple[str, str]]:
    """Digest of artifacts/benchmarks and docs/data, including absence."""
    entries = []
    for path in (wc.REPO_ROOT / "artifacts" / "benchmarks", wc.REPO_ROOT / "docs" / "data"):
        if path.is_dir():
            for item in sorted(path.rglob("*")):
                if item.is_file():
                    entries.append((str(item), hashlib.sha256(item.read_bytes()).hexdigest()))
        else:
            entries.append((str(path), "absent"))
    return entries


def test_dry_run_is_the_default_and_runs_nothing(monkeypatch, capsys):
    calls = fake_run(monkeypatch)

    code = wc.main(["sync-check"])
    out = capsys.readouterr().out

    assert code == 0
    assert calls == []
    assert "D:\\Weightless\\v0.1.0" in out
    assert "D:\\OllamaModels" in out
    assert "qwen3.8:27b" in out
    assert "2048" in out
    assert "executed: no" in out


def test_execute_runs_the_resolved_command(monkeypatch, capsys):
    calls = fake_run(monkeypatch)

    assert wc.main(["sync-check", "--execute"]) == 0
    capsys.readouterr()

    assert len(calls) == 1
    assert calls[0][-1] == "--check"
    assert calls[0][-2].endswith("sync_site.py")


def test_an_execute_failure_propagates_its_exit_code(monkeypatch, capsys):
    fake_run(monkeypatch, code=3)

    assert wc.main(["sync-check", "--execute"]) == 3
    capsys.readouterr()


def test_a_c_drive_store_is_rejected(monkeypatch, capsys):
    monkeypatch.setenv("WEIGHTLESS_HOME", r"C:\temp\store")

    assert wc.main(["sync-check"]) == 2
    assert "routed to C:" in capsys.readouterr().err


def test_eval_paired_lists_both_quant_commands(monkeypatch, capsys):
    calls = fake_run(monkeypatch)

    assert wc.main(["eval-paired"]) == 0
    out = capsys.readouterr().out

    assert calls == []
    commands = [line for line in out.splitlines() if line.startswith("command: ")]
    assert len(commands) == 2
    assert "weightless-v6-q4" in out
    assert "weightless-v6-q8" in out


def test_manifest_targets_the_d_store(monkeypatch, capsys):
    fake_run(monkeypatch)

    assert wc.main(["manifest"]) == 0
    out = capsys.readouterr().out

    assert "student-multi-v6" in out
    assert "release-manifest.json" in out


def test_dry_runs_never_touch_the_ledger(monkeypatch, capsys):
    fake_run(monkeypatch)
    before = ledger_digests()
    ledger = str(wc.REPO_ROOT / "docs" / "data" / "benchmarks.json")

    for command in ("preflight", "eval-paired", "sync-check", "manifest"):
        assert wc.main([command]) == 0
    assert wc.main(["compare", "--base", ledger, "--candidate", ledger]) == 0
    capsys.readouterr()

    assert ledger_digests() == before
    payload = json.loads(
        (wc.REPO_ROOT / "docs" / "data" / "benchmarks.json").read_text(encoding="utf-8")
    )
    pending = [row for row in payload["tiers"] if row["measured"] is False]
    assert {row["tier"] for row in pending} >= {
        "tier1_constrained_cpu",
        "tier2_extreme_edge",
    }


def test_compare_fixtures_dry_run_prints_both_pairs(monkeypatch, capsys):
    calls = fake_run(monkeypatch)

    assert wc.main(["compare-fixtures"]) == 0
    out = capsys.readouterr().out

    assert calls == []
    assert str(wc.FIXTURE_DIR) in out
    assert "base.json" in out
    assert "candidate.json" in out
    assert "regressed.json" in out
    assert "D:\\Weightless\\v0.1.0" in out
    assert "D:\\OllamaModels" in out
    assert "qwen3.8:27b" in out
    assert "2048" in out
    commands = [line for line in out.splitlines() if line.startswith("command: ")]
    assert len(commands) == 2
    for line in commands:
        assert "--fail-on-regression" in line
        for flag in (
            "--max-wrapper-leak-delta",
            "--max-schema-syntax-error-delta",
            "--max-policy-violation-delta",
            "--max-semantic-miss-delta",
        ):
            assert flag in line


def test_compare_fixtures_execute_accepts_a_regressed_second_pair(monkeypatch, capsys):
    calls = fake_run(monkeypatch, codes=[0, 1])

    assert wc.main(["compare-fixtures", "--execute"]) == 0
    capsys.readouterr()

    assert len(calls) == 2
    assert "candidate.json" in " ".join(calls[0])
    assert "regressed.json" in " ".join(calls[1])


def test_compare_fixtures_execute_fails_when_the_passing_pair_fails(monkeypatch, capsys):
    fake_run(monkeypatch, codes=[1, 1])

    assert wc.main(["compare-fixtures", "--execute"]) == 1
    assert "passing fixture pair" in capsys.readouterr().err


def test_compare_fixtures_execute_fails_when_the_regressed_pair_passes(
    monkeypatch, capsys
):
    fake_run(monkeypatch, codes=[0, 0])

    assert wc.main(["compare-fixtures", "--execute"]) == 1
    assert "did not breach" in capsys.readouterr().err


def test_compare_fixtures_never_mutates_the_ledger_or_artifacts(monkeypatch, capsys):
    fake_run(monkeypatch, codes=[0, 1])
    before = watched_digest()

    assert wc.main(["compare-fixtures"]) == 0
    assert wc.main(["compare-fixtures", "--execute"]) == 0
    capsys.readouterr()

    assert watched_digest() == before
