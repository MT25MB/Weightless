"""Offline tests for the release quality gate, using temporary directories."""

from __future__ import annotations

from types import SimpleNamespace

from scripts import check_quality as cq


def write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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
