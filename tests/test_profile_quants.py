"""Offline tests for the quantization profiler."""

from __future__ import annotations

import json

import pytest

from scripts import profile_quants as pq


def test_mock_profile_covers_every_pair(tmp_path):
    profiles = pq.profile(
        ["Q8_0", "Q4_K_M"], ["cli_helper", "regex_builder"], tmp_path, mock=True
    )

    assert len(profiles) == 4
    assert all(item.measured and item.mock for item in profiles)
    assert all(item.guardrail_pass_rate == 1.0 for item in profiles)
    assert all(item.p95_latency_ms is not None for item in profiles)


def test_missing_artifact_becomes_a_labelled_placeholder(tmp_path):
    profiles = pq.profile(["Q8_0"], ["cli_helper", "json_formatter"], tmp_path, mock=False)

    assert len(profiles) == 2
    assert all(not item.measured for item in profiles)
    assert all(item.p95_latency_ms is None for item in profiles)
    assert all("no Q8_0 GGUF" in item.note for item in profiles)


def test_markdown_labels_placeholders(tmp_path):
    profiles = [
        pq.QuantProfile("Q8_0", "cli_helper", measured=True, mock=True, rows=1),
        pq.placeholder("Q4_K_M", "regex_builder", "missing artifact"),
    ]

    markdown = pq.render_markdown(profiles, tmp_path, True)

    assert "| Q8_0 | cli_helper |" in markdown
    assert "unmeasured placeholder" in markdown


def test_dry_run_writes_nothing(tmp_path, capsys):
    assert pq.main(["--mock", "--dry-run", "--report-dir", str(tmp_path)]) == 0

    assert not list(tmp_path.glob("*"))
    assert "no files written" in capsys.readouterr().out


def test_mock_run_writes_json_and_markdown(tmp_path):
    assert (
        pq.main(
            [
                "--mock",
                "--quant", "Q8_0,Q4_K_M",
                "--tasks", "cli_helper",
                "--report-dir", str(tmp_path),
            ]
        )
        == 0
    )

    report = json.loads(next(tmp_path.glob("quant-profile-*.json")).read_text(encoding="utf-8"))
    assert report["mock"] is True
    assert [item["quant"] for item in report["results"]] == ["Q8_0", "Q4_K_M"]
    assert all(item["measured"] for item in report["results"])
    assert next(tmp_path.glob("quant-profile-*.md")).is_file()


def test_unknown_quant_or_task_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        pq.main(["--mock", "--quant", "Q2_K", "--report-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        pq.main(["--mock", "--tasks", "nope", "--report-dir", str(tmp_path)])


def test_a_c_model_dir_fails_a_real_profile(tmp_path):
    with pytest.raises(SystemExit):
        pq.main(["--model-dir", r"C:\temp\models", "--report-dir", str(tmp_path)])


def test_a_c_model_dir_is_labelled_in_mock(tmp_path, capsys):
    code = pq.main(
        ["--mock", "--model-dir", r"C:\temp\models", "--report-dir", str(tmp_path)]
    )

    assert code == 0
    assert "mock: C: path allowed" in capsys.readouterr().err


def test_a_failing_predictor_is_recorded_not_fatal(capsys):
    def broken(prompt):
        raise RuntimeError("server dropped")

    profile = pq.profile_task(
        "Q4_K_M", "cli_helper", broken, 0, mock=False, peak_rss_bytes=0
    )

    assert profile.measured is True
    assert profile.guardrail_pass_rate == 0.0
    assert "prediction error" in profile.note
    assert "server dropped" in capsys.readouterr().err


def test_think_wrapped_answers_pass_the_guardrail():
    rows = pq.load_rows("cli_helper")
    by_prompt = {row["prompt"]: row["response"] for row in rows}
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)

    def predictor(prompt):
        return think_open + "why" + think_close + "\n" + by_prompt[prompt]

    profile = pq.profile_task(
        "Q4_K_M", "cli_helper", predictor, 0, mock=False, peak_rss_bytes=0
    )

    assert profile.guardrail_pass_rate == 1.0


def test_a_valid_profile_report_passes_the_schema():
    payload = {
        "generated_at": "2026-12-11T00:00:00Z",
        "mock": True,
        "model_dir": r"D:\Weightless\v0.1.0",
        "results": [
            pq.QuantProfile(
                "Q4_K_M",
                "cli_helper",
                measured=True,
                mock=True,
                rows=1,
                p95_latency_ms=1.0,
                mean_latency_ms=1.0,
                tokens_per_second=1.0,
                guardrail_pass_rate=1.0,
            ).to_dict()
        ],
    }

    assert pq.validate_profile_report(payload) == []


def test_an_unmeasured_row_with_numbers_is_flagged():
    row = pq.QuantProfile(
        "Q4_K_M", "cli_helper", measured=False, mock=False, p95_latency_ms=5.0, note="x"
    ).to_dict()
    payload = {"generated_at": "t", "mock": False, "model_dir": "D:", "results": [row]}

    problems = pq.validate_profile_report(payload)

    assert any("unmeasured but has p95_latency_ms" in problem for problem in problems)


def test_a_row_without_a_measured_flag_is_flagged():
    row = pq.QuantProfile("Q4_K_M", "cli_helper", measured=True, mock=True).to_dict()
    del row["measured"]
    payload = {"generated_at": "t", "mock": True, "model_dir": "D:", "results": [row]}

    problems = pq.validate_profile_report(payload)

    assert any("measured must be a boolean" in problem for problem in problems)


def test_profile_resolves_the_artifact_from_the_model_dir(tmp_path, monkeypatch):
    home = tmp_path / "home"
    gguf = (
        home
        / "artifacts"
        / "student-multi-v6"
        / "q4_k_m"
        / "student-multi-v6.q4_k_m.gguf"
    )
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"x" * 32)

    class FakeProcess:
        pid = 1

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_profile(quant, task, predict, artifact_bytes, **kwargs):
        return pq.QuantProfile(
            quant, task, measured=True, mock=False, artifact_bytes=artifact_bytes
        )

    monkeypatch.setattr(pq, "start_server", lambda server, model, port: FakeProcess())
    monkeypatch.setattr(pq, "server_peak_rss", lambda process: None)
    monkeypatch.setattr(pq, "profile_task", fake_profile)
    monkeypatch.setattr(pq.em, "make_http_predictor", lambda *a, **k: (lambda p: p))

    profiles = pq.profile(["Q4_K_M"], ["cli_helper"], home, mock=False)

    assert len(profiles) == 1
    assert profiles[0].measured is True
    assert profiles[0].artifact_bytes == 32


def test_a_server_that_fails_to_start_is_a_labelled_placeholder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    gguf = (
        home / "artifacts" / "student-multi-v6" / "q4_k_m" / "s.q4_k_m.gguf"
    )
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"x")

    def broken(*args, **kwargs):
        raise RuntimeError("llama-server did not become ready")

    monkeypatch.setattr(pq, "start_server", broken)

    profiles = pq.profile(
        ["Q4_K_M"], ["cli_helper", "json_formatter"], home, mock=False
    )

    assert len(profiles) == 2
    assert all(profile.measured is False for profile in profiles)
    assert all("did not become ready" in profile.note for profile in profiles)


def test_a_server_that_ignores_terminate_is_killed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    gguf = (
        home / "artifacts" / "student-multi-v6" / "q4_k_m" / "s.q4_k_m.gguf"
    )
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"x")

    class StubbornProcess:
        pid = 1
        killed = False

        def terminate(self):
            pass

        def wait(self, timeout=None):
            if not self.killed:
                raise pq.subprocess.TimeoutExpired("llama-server", timeout)
            return 0

        def kill(self):
            self.killed = True

    process = StubbornProcess()
    monkeypatch.setattr(pq, "start_server", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        pq,
        "profile_task",
        lambda *args, **kwargs: pq.QuantProfile(
            "Q4_K_M", "cli_helper", measured=True, mock=False
        ),
    )

    profiles = pq.profile(["Q4_K_M"], ["cli_helper"], home, mock=False)

    assert process.killed is True
    assert len(profiles) == 1


def test_the_model_dir_policy_spares_mock_but_not_real_runs(capsys):
    from pathlib import Path

    c_path = Path(r"C:\models")

    assert pq.model_dir_problems(c_path, mock=False)
    assert pq.model_dir_problems(c_path, mock=True) == []
    assert "mock: C: path allowed" in capsys.readouterr().err
    assert pq.model_dir_problems(Path(r"D:\Weightless\v0.1.0"), mock=False) == []


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("not a report", ["report is not an object"]),
        (
            {},
            [
                "missing field: generated_at",
                "missing field: mock",
                "mock must be a boolean",
                "results must be a list",
            ],
        ),
        ({"generated_at": "t", "mock": "yes", "results": []}, ["mock must be a boolean"]),
        ({"generated_at": "t", "mock": True, "results": {}}, ["results must be a list"]),
        ({"generated_at": "t", "mock": True, "results": ["nope"]}, ["results[0] is not an object"]),
        (
            {"generated_at": "t", "mock": True, "results": [{"task": "t", "measured": True}]},
            [
                "results[0].quant must be a non-empty string",
                "results[0]: measured but missing p95_latency_ms",
                "results[0]: measured but missing mean_latency_ms",
                "results[0]: measured but missing tokens_per_second",
                "results[0]: measured but missing guardrail_pass_rate",
            ],
        ),
        (
            {"generated_at": "t", "mock": True, "results": [{"quant": "q", "task": "", "measured": True}]},
            [
                "results[0].task must be a non-empty string",
                "results[0]: measured but missing p95_latency_ms",
                "results[0]: measured but missing mean_latency_ms",
                "results[0]: measured but missing tokens_per_second",
                "results[0]: measured but missing guardrail_pass_rate",
            ],
        ),
    ],
)
def test_malformed_profile_reports_are_flagged(payload, expected):
    assert pq.validate_profile_report(payload) == expected


@pytest.mark.parametrize("task", ["cli_helper", "json_formatter", "regex_builder"])
def test_golden_rows_load_through_their_validators(task):
    rows = pq.load_rows(task)

    assert rows
    for row in rows:
        assert {"prompt", "response", "task_id"} <= set(row)


def test_unmeasured_profiles_serialize_without_numbers():
    row = pq.placeholder("Q4_K_M", "cli_helper", "artifact missing").to_dict()

    assert row["measured"] is False
    assert row["note"] == "artifact missing"
    for field in pq.PROFILE_METRIC_FIELDS:
        assert row[field] is None
    assert row["peak_rss_human"] is None
    assert row["artifact_human"] is None


def test_measured_profiles_render_human_sizes():
    profile = pq.QuantProfile(
        quant="Q4_K_M",
        task="cli_helper",
        measured=True,
        mock=False,
        peak_rss_bytes=2 * 1024**2,
        artifact_bytes=3 * 1024**2,
    )

    row = profile.to_dict()

    assert row["peak_rss_human"] == "2.0 MiB"
    assert row["artifact_human"] == "3.0 MiB"


def test_a_measured_row_without_metrics_is_flagged():
    payload = {
        "generated_at": "t",
        "mock": False,
        "results": [{"quant": "q", "task": "t", "measured": True}],
    }

    problems = pq.validate_profile_report(payload)

    assert "results[0]: measured but missing p95_latency_ms" in problems
