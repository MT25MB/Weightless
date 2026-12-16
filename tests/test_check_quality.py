"""Offline tests for the release quality gate, using temporary directories."""

from __future__ import annotations

import json
from types import SimpleNamespace

from scripts import check_quality as cq


def write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


SAMPLE_BENCHMARKS = {
    "status": "sample",
    "note": "No run yet. Every figure is pending.",
    "tiers": [{"tier": "tier1_constrained_cpu", "measured": False, "p95_latency_ms": None}],
    "candidates": [
        {"name": "student", "measured": False, "verifier_pass_rate": None}
    ],
}


def write_site_data(root, payload, *, js_payload=None):
    write(root / "docs" / "index.html", '<script src="data/benchmarks.js"></script>')
    write(
        root / "docs" / "data" / "benchmarks.json",
        json.dumps(payload),
    )
    write(
        root / "docs" / "data" / "benchmarks.js",
        "window.weightlessResults = "
        + json.dumps(payload if js_payload is None else js_payload)
        + ";\n",
    )


def test_clean_tree_has_no_findings(tmp_path):
    write(tmp_path / "README.md", "# Weightless\n\n[Site](docs/index.html)\n")
    write(
        tmp_path / "docs" / "index.html",
        '<link href="styles.css" rel="stylesheet">'
        '<a href="#what">What</a><section id="what"></section>',
    )
    write(tmp_path / "docs" / "styles.css", "body { color: black; }")

    findings = cq.run_checks(tmp_path, run_tests=False, tracked_files=[])

    assert findings == []


def test_broken_markdown_links_detected(tmp_path):
    readme = tmp_path / "README.md"
    write(
        readme,
        "[missing](docs/nope.md)\n"
        "![img](assets/missing.png)\n"
        "[ok](https://example.com)\n"
        "[anchor](#top)\n"
        "[real](docs/index.html)\n",
    )
    write(tmp_path / "docs" / "index.html", "<p>hi</p>")

    findings = cq.check_markdown_links(readme)

    assert len(findings) == 2
    assert all(finding.check == "link" and finding.severity == "error" for finding in findings)
    assert {finding.message for finding in findings} == {
        "broken relative link: docs/nope.md",
        "broken relative link: assets/missing.png",
    }


def test_broken_site_asset_and_anchor_detected(tmp_path):
    page = tmp_path / "docs" / "index.html"
    write(
        page,
        '<link href="missing.css" rel="stylesheet">'
        '<a href="#gone">x</a><div id="here"></div>'
        '<a href="https://example.com">external is fine</a>',
    )

    findings = cq.check_site_links(page)

    assert len(findings) == 2
    messages = {finding.message for finding in findings}
    assert messages == {"missing asset: missing.css", "missing anchor: #gone"}


def test_referenced_yaml_must_exist_and_parse(tmp_path):
    write(tmp_path / "README.md", "See `configs/tasks/missing.yaml` for details.\n")
    write(tmp_path / "configs" / "tasks" / "ok.yaml", "task_id: ok\n")
    write(tmp_path / "configs" / "tasks" / "bad.yaml", "task_id: [\n")

    findings = cq.check_yaml_configs(tmp_path, [tmp_path / "README.md"])

    messages = " ".join(finding.message for finding in findings)
    assert "configs/tasks/missing.yaml" in messages
    assert "invalid YAML" in messages
    assert all(finding.severity == "error" for finding in findings)


def test_tracked_model_binary_and_pycache_are_errors(tmp_path):
    findings = cq.check_artifacts(
        tmp_path,
        tracked=[
            "artifacts/student.gguf",
            "src/weightless/perf.py",
            "tests/__pycache__/test_x.pyc",
        ],
    )

    errors = [finding for finding in findings if finding.severity == "error"]
    assert {finding.path for finding in errors} == {
        "artifacts/student.gguf",
        "tests/__pycache__/test_x.pyc",
    }
    assert {finding.check for finding in errors} == {"artifact", "pycache"}


def test_other_weight_formats_are_tracked_errors(tmp_path):
    findings = cq.check_artifacts(
        tmp_path, tracked=["weights/model.h5", "weights/model.tflite"]
    )

    errors = [finding for finding in findings if finding.severity == "error"]
    assert {finding.path for finding in errors} == {
        "weights/model.h5",
        "weights/model.tflite",
    }


def test_release_folder_binaries_and_pycache_warn(tmp_path):
    write(tmp_path / "artifacts" / "student-q4" / "model.gguf", "weights")
    write(tmp_path / "runs" / "demo" / "adapter.safetensors", "weights")
    (tmp_path / "dist" / "__pycache__").mkdir(parents=True)

    findings = cq.check_artifacts(tmp_path, tracked=[])

    warnings = [finding for finding in findings if finding.severity == "warning"]
    assert len(warnings) == 3
    assert sum(1 for finding in warnings if finding.check == "artifact") == 2
    assert sum(1 for finding in warnings if finding.check == "pycache") == 1


def test_pytest_stage_is_injected_not_executed(tmp_path):
    ok = cq.run_pytest(tmp_path, runner=lambda *a, **k: SimpleNamespace(returncode=0))
    failed = cq.run_pytest(tmp_path, runner=lambda *a, **k: SimpleNamespace(returncode=1))

    assert ok.severity == "ok"
    assert failed.severity == "error"
    assert "exit code 1" in failed.message


def test_main_exit_codes(tmp_path, capsys):
    write(tmp_path / "artifacts" / "model.bin", "weights")

    assert cq.main(["--repo-root", str(tmp_path), "--skip-tests"]) == 0
    assert "warning" in capsys.readouterr().out

    assert cq.main(["--repo-root", str(tmp_path), "--skip-tests", "--strict"]) == 1

    write(tmp_path / "README.md", "[broken](docs/nope.md)\n")
    assert cq.main(["--repo-root", str(tmp_path), "--skip-tests"]) == 1


def test_site_assets_clean_when_referenced_and_labelled(tmp_path):
    write_site_data(tmp_path, SAMPLE_BENCHMARKS)

    assert cq.check_site_assets(tmp_path) == []


def test_unreferenced_json_asset_is_flagged(tmp_path):
    write_site_data(tmp_path, SAMPLE_BENCHMARKS)
    write(tmp_path / "docs" / "data" / "orphan.json", "{}")

    findings = cq.check_site_assets(tmp_path)

    assert any("not referenced" in finding.message for finding in findings)


def test_sample_entry_with_measurement_is_flagged(tmp_path):
    payload = {
        **SAMPLE_BENCHMARKS,
        "tiers": [{"tier": "tier1", "measured": True, "p95_latency_ms": 12.5}],
    }
    write_site_data(tmp_path, payload)

    messages = " ".join(finding.message for finding in cq.check_site_assets(tmp_path))

    assert "marked measured" in messages
    assert "has p95_latency_ms" in messages


def test_sample_without_pending_note_is_flagged(tmp_path):
    write_site_data(tmp_path, {**SAMPLE_BENCHMARKS, "note": "Results."})

    findings = cq.check_site_assets(tmp_path)

    assert any("pending" in finding.message for finding in findings)


def test_measured_entries_are_allowed(tmp_path):
    payload = {
        "status": "synced",
        "note": "Synced from report files.",
        "tiers": [
            {
                "tier": "tier1_constrained_cpu",
                "measured": True,
                "p95_latency_ms": 12.5,
                "verifier_pass_rate": 1.0,
            }
        ],
    }
    write_site_data(tmp_path, payload)

    assert cq.check_site_assets(tmp_path) == []


def test_mock_status_needs_a_label_and_unmeasured_entries(tmp_path):
    payload = {
        "status": "mock",
        "note": "Mock run reports: the figures are not model measurements.",
        "tiers": [{"tier": "tier1_constrained_cpu", "measured": False}],
    }
    write_site_data(tmp_path, payload)
    assert cq.check_site_assets(tmp_path) == []

    write_site_data(
        tmp_path,
        {**payload, "tiers": [{"tier": "tier1_constrained_cpu", "measured": True}]},
    )
    messages = " ".join(finding.message for finding in cq.check_site_assets(tmp_path))
    assert "mock entry marked measured" in messages

    write_site_data(tmp_path, {**payload, "note": "Mock run."})
    messages = " ".join(finding.message for finding in cq.check_site_assets(tmp_path))
    assert "mock data must say it is not a model measurement" in messages


def test_unmeasured_entry_with_numbers_is_flagged_in_synced_payload(tmp_path):
    payload = {
        "status": "synced",
        "note": "Synced from report files.",
        "tiers": [{"tier": "tier1", "measured": False, "p95_latency_ms": 12.5}],
    }
    write_site_data(tmp_path, payload)

    messages = " ".join(finding.message for finding in cq.check_site_assets(tmp_path))

    assert "unmeasured entry has p95_latency_ms" in messages


def test_mock_payload_may_show_mock_numbers(tmp_path):
    payload = {
        "status": "mock",
        "note": "Mock run reports: the figures are not model measurements.",
        "tiers": [{"tier": "tier1", "measured": False, "p95_latency_ms": 0.1}],
    }
    write_site_data(tmp_path, payload)

    assert cq.check_site_assets(tmp_path) == []


def test_js_payload_mismatch_is_flagged(tmp_path):
    write_site_data(
        tmp_path, SAMPLE_BENCHMARKS, js_payload={**SAMPLE_BENCHMARKS, "status": "synced"}
    )

    findings = cq.check_site_assets(tmp_path)

    assert any("does not match" in finding.message for finding in findings)


def test_invalid_data_js_payload_is_flagged(tmp_path):
    write(tmp_path / "docs" / "index.html", '<script src="data/bad.js"></script>')
    write(tmp_path / "docs" / "data" / "bad.js", "window.bad = {not json};\n")

    findings = cq.check_site_assets(tmp_path)

    assert any("not valid JSON" in finding.message for finding in findings)


def test_run_checks_includes_site_assets(tmp_path):
    write(tmp_path / "README.md", "# Weightless\n")
    write_site_data(tmp_path, SAMPLE_BENCHMARKS)
    write(tmp_path / "docs" / "data" / "orphan.json", "{}")

    findings = cq.run_checks(tmp_path, run_tests=False, tracked_files=[])

    assert any(finding.check == "site" for finding in findings)


def test_a_c_storage_path_in_a_config_is_flagged(tmp_path):
    write(
        tmp_path / "configs" / "teacher.yaml",
        'storage:\n  datasets_dir: "C:/weightless/data"\n',
    )

    findings = cq.check_storage_paths(tmp_path)

    assert len(findings) == 1
    assert findings[0].check == "storage"
    assert findings[0].severity == "error"
    assert "teacher.yaml:2" in findings[0].path


def test_a_lowercase_c_storage_path_in_the_env_template_is_flagged(tmp_path):
    write(tmp_path / ".env.example", "WEIGHTLESS_HOME=c:\\Weightless\\v0.1.0\n")

    findings = cq.check_storage_paths(tmp_path)

    assert len(findings) == 1
    assert findings[0].check == "storage"
    assert ".env.example:1" in findings[0].path


def test_fragment_and_query_links_resolve_to_the_target_file(tmp_path):
    (tmp_path / "guide.md").write_text("# top\n", encoding="utf-8")
    page = tmp_path / "page.md"
    page.write_text("[a](guide.md#top) [b](guide.md?raw=1)\n", encoding="utf-8")

    assert cq.check_markdown_links(page) == []


def test_reference_style_links_are_checked(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("[label]: missing.md\n", encoding="utf-8")

    findings = cq.check_markdown_links(page)

    assert findings and "missing.md" in findings[0].message


def test_external_links_are_ignored(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("[x](https://example.com) [y](mailto:a@b.c)\n", encoding="utf-8")

    assert cq.check_markdown_links(page) == []


def test_a_non_mapping_yaml_config_is_flagged(tmp_path):
    write(tmp_path / "configs" / "list.yaml", "- just a list\n")

    findings = cq.check_yaml_configs(tmp_path, [])

    assert any("expected a mapping" in finding.message for finding in findings)


def test_a_comment_mentioning_c_is_not_flagged(tmp_path):
    write(tmp_path / "configs" / "teacher.yaml", "# never write to C:\\\nmodel: x\n")

    assert cq.check_storage_paths(tmp_path) == []


def test_the_real_configs_route_storage_to_d():
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    assert cq.check_storage_paths(repo_root) == []


def test_missing_git_metadata_skips_only_the_tracked_checks(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.gguf").write_bytes(b"w")

    findings = cq.check_artifacts(tmp_path, None)

    assert [finding.severity for finding in findings] == ["warning"]
    assert findings[0].check == "artifact"


def test_a_failing_pytest_run_is_an_error_finding(tmp_path):
    class Result:
        returncode = 2

    finding = cq.run_pytest(tmp_path, runner=lambda command, cwd: Result())

    assert finding.check == "pytest"
    assert finding.severity == "error"
    assert "exit code 2" in finding.message


def test_unknown_status_and_unflagged_entries_are_errors(tmp_path):
    path = tmp_path / "benchmarks.json"

    unknown = cq.check_benchmark_labels(path, {"status": "weird", "tiers": []})
    assert [finding.severity for finding in unknown] == ["error"]
    assert "unknown benchmark status" in unknown[0].message

    findings = cq.check_benchmark_labels(
        path, {"status": "synced", "tiers": ["junk", {"tier": "t"}]}
    )
    assert [finding.message for finding in findings] == ["t: missing measured flag"]


def test_collect_doc_files_gathers_docs_and_site_pages(tmp_path):
    (tmp_path / "README.md").write_text("# r\n", encoding="utf-8")
    (tmp_path / "MODEL_CARD.md").write_text("# m\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "b.html").write_text("<html></html>", encoding="utf-8")
    (tmp_path / "docs" / "a.html").write_text("<html></html>", encoding="utf-8")

    files = cq.collect_doc_files(tmp_path)

    assert [path.name for path in files] == ["README.md", "MODEL_CARD.md", "a.html", "b.html"]
    assert cq.collect_doc_files(tmp_path / "missing") == []
