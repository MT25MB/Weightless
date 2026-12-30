"""Static site checks: markup, internal links, tab wiring and CSS floor rules."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "docs"
INDEX = SITE_DIR / "index.html"
STYLES = SITE_DIR / "styles.css"
SCRIPT = SITE_DIR / "main.js"
REPO_URL = "https://github.com/MT25MB/Weightless"
HF_URL = "https://huggingface.co/MT-25/Weightless"
ALLOWED_EXTERNAL_URLS = (REPO_URL, HF_URL)


class SiteParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.anchor_hrefs: list[str] = []
        self.asset_refs: list[str] = []
        self.aria_controls: list[str] = []
        self.aria_labelledby: list[str] = []
        self.roles: list[tuple[str, str | None]] = []
        self.svgs: list[dict] = []
        self.image_refs: list[str] = []
        self.tier_buttons: list[dict] = []
        self.student_buttons: list[dict] = []
        self.lang: str | None = None
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "html":
            self.lang = values.get("lang")
        if tag == "title":
            self._in_title = True
        if tag == "a" and values.get("href"):
            self.anchor_hrefs.append(values["href"])
        asset_ref = values.get("href") if tag == "link" else values.get("src")
        if tag in {"link", "script"} and asset_ref:
            self.asset_refs.append(asset_ref)
        if values.get("aria-controls"):
            self.aria_controls.append(values["aria-controls"])
        if values.get("aria-labelledby"):
            self.aria_labelledby.append(values["aria-labelledby"])
        if values.get("role"):
            self.roles.append((values["role"], values.get("id")))
        if tag == "svg":
            self.svgs.append(values)
        if tag in {"image", "use"}:
            ref = values.get("href") or values.get("xlink:href")
            if ref:
                self.image_refs.append(ref)
        if tag == "button" and values.get("data-tier"):
            self.tier_buttons.append(values)
        if tag == "button" and values.get("data-model"):
            self.student_buttons.append(values)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data


@pytest.fixture(scope="module")
def parser() -> SiteParser:
    parsed = SiteParser()
    parsed.feed(INDEX.read_text(encoding="utf-8"))
    return parsed


@pytest.fixture(scope="module")
def css() -> str:
    return STYLES.read_text(encoding="utf-8")


def test_site_files_exist():
    for path in (
        INDEX,
        STYLES,
        SCRIPT,
        SITE_DIR / ".nojekyll",
        SITE_DIR / "data" / "benchmarks.js",
        SITE_DIR / "data" / "benchmarks.json",
        SITE_DIR / "data" / "task_examples.js",
    ):
        assert path.is_file(), f"missing site file: {path}"


def test_document_metadata(parser):
    assert parser.lang == "en"
    assert "Weightless" in parser.title
    assert REPO_URL in parser.anchor_hrefs


def test_internal_anchor_links_resolve(parser):
    anchors = [href[1:] for href in parser.anchor_hrefs if href.startswith("#")]
    assert anchors, "expected in-page navigation links"
    missing = [anchor for anchor in anchors if anchor not in parser.ids]
    assert not missing, f"broken anchor links: {missing}"


def test_local_asset_links_exist(parser):
    local_refs = [
        ref for ref in parser.anchor_hrefs + parser.asset_refs if not ref.startswith("#")
    ]
    for ref in local_refs:
        if ref.startswith(("http://", "https://")):
            assert ref.startswith(ALLOWED_EXTERNAL_URLS), f"unexpected external link: {ref}"
            continue
        assert (SITE_DIR / ref).is_file(), f"missing local asset: {ref}"


def test_tabs_are_fully_wired(parser):
    tablists = [role for role in parser.roles if role[0] == "tablist"]
    tabpanels = [role for role in parser.roles if role[0] == "tabpanel"]
    assert len(tablists) == 3  # pipeline, tiers, benchmarks
    assert len(tabpanels) == 13  # 7 stages + 4 tiers + 2 benchmark views

    missing = [target for target in parser.aria_controls if target not in parser.ids]
    assert not missing, f"aria-controls points at missing ids: {missing}"
    panel_ids = {panel_id for role, panel_id in tabpanels}
    assert set(parser.aria_controls) == panel_ids
    assert all(label in parser.ids for label in parser.aria_labelledby)


def test_required_sections_present(parser):
    for section in ("what", "pipeline", "tiers", "benchmarks", "quickstart"):
        assert section in parser.ids, f"missing section: {section}"


def test_no_placeholder_copy():
    text = INDEX.read_text(encoding="utf-8").lower()
    for marker in ("lorem ipsum", "todo", "fixme", "__"):
        assert marker not in text, f"placeholder marker found: {marker}"


def test_css_uses_tokens_and_floor_rules(css):
    assert ":root" in css
    assert "--paper:" in css and "--ink:" in css
    assert ":focus-visible" in css
    assert "prefers-reduced-motion" in css
    assert "overflow-x: clip" in css
    assert "transition: all" not in css
    assert "100vw" not in css


def test_css_has_no_tracked_capitals(css):
    assert "text-transform: uppercase" not in css
    assert "letter-spacing: 0.1em" not in css


def test_readme_links_site_and_repo():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert REPO_URL in readme
    assert "docs/index.html" in readme

WORKFLOWS = REPO_ROOT / ".github" / "workflows"
PAGES_WORKFLOW = WORKFLOWS / "pages.yml"
CI_WORKFLOW = WORKFLOWS / "ci.yml"


def load_workflow(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def workflow_triggers(workflow: dict) -> dict:
    # PyYAML follows YAML 1.1, where a bare `on:` key parses as boolean True.
    return workflow.get("on") or workflow.get(True)


def workflow_uses(job: dict) -> list[str]:
    return [step["uses"] for step in job["steps"] if "uses" in step]


def test_pages_workflow_is_valid():
    workflow = load_workflow(PAGES_WORKFLOW)
    triggers = workflow_triggers(workflow)
    assert "workflow_dispatch" in triggers
    assert triggers["push"]["branches"] == ["main"]

    # The build only reads the repo; the deploy job gets the Pages permissions.
    assert workflow["permissions"] == {"contents": "read"}

    build = workflow["jobs"]["build"]
    deploy = workflow["jobs"]["deploy"]
    assert deploy["needs"] == "build"
    assert deploy["permissions"] == {
        "contents": "read",
        "pages": "write",
        "id-token": "write",
    }
    assert deploy["environment"]["name"] == "github-pages"

    uses = workflow_uses(build) + workflow_uses(deploy)
    for action in (
        "actions/checkout@",
        "actions/configure-pages@",
        "actions/upload-pages-artifact@",
        "actions/deploy-pages@",
    ):
        assert any(entry.startswith(action) for entry in uses), action

    upload = next(
        step
        for step in build["steps"]
        if step.get("uses", "").startswith("actions/upload-pages-artifact")
    )
    assert upload["with"]["path"] == "docs"
    assert (REPO_ROOT / upload["with"]["path"] / "index.html").is_file()

    # Asset URLs are stamped per deploy so a cached stylesheet or script can
    # never mix with newer HTML.
    stamp = next(
        step for step in build["steps"] if step.get("name") == "Stamp asset versions"
    )
    assert "styles.css?v=" in stamp["run"]
    assert "main.js?v=" in stamp["run"]


def test_ci_workflow_runs_checks_with_least_privilege():
    workflow = load_workflow(CI_WORKFLOW)
    triggers = workflow_triggers(workflow)
    assert "push" in triggers
    assert "pull_request" in triggers
    assert workflow["permissions"] == {"contents": "read"}

    job = workflow["jobs"]["checks"]
    assert job["runs-on"] == "ubuntu-latest"
    uses = workflow_uses(job)
    assert any(entry.startswith("actions/checkout@") for entry in uses)
    assert any(entry.startswith("actions/setup-python@") for entry in uses)
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert "python -m pytest" in runs
    assert "scripts/check_quality.py" in runs
    assert "docs/index.html" in runs
    assert ".github/workflows" in runs


@pytest.mark.parametrize("workflow_path", [CI_WORKFLOW, PAGES_WORKFLOW])
def test_workflows_pin_actions_and_avoid_write_all(workflow_path):
    workflow = load_workflow(workflow_path)
    dumped = json.dumps(workflow)
    assert "write-all" not in dumped
    assert "pull_request_target" not in dumped
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                assert re.match(r"^[\w.-]+/[\w.-]+@v?\d", step["uses"]), step["uses"]


def test_workflow_site_checks_reference_existing_files():
    for workflow_path in (CI_WORKFLOW, PAGES_WORKFLOW):
        text = workflow_path.read_text(encoding="utf-8")
        checked = re.findall(r"test -f (docs/\S+)", text)
        assert checked, workflow_path
        for relative in checked:
            assert (REPO_ROOT / relative).is_file(), relative

def test_inline_diagrams_are_accessible_and_self_contained(parser):
    assert len(parser.svgs) >= 2
    for svg in parser.svgs:
        assert svg.get("role") == "img"
        assert svg.get("viewbox"), "an SVG needs a viewBox to scale cleanly"
        label = svg.get("aria-labelledby")
        assert label and label in parser.ids, "each SVG needs a resolvable title"
    assert parser.image_refs == [], "diagrams must not reference external images"

def test_clipboard_failure_is_handled_in_main_js():
    """Static check: there is no JS test runner, so assert the handler exists."""
    source = (SITE_DIR / "main.js").read_text(encoding="utf-8")
    assert "writeText" in source
    assert ".catch(" in source

def test_keyframes_only_animate_transform_and_opacity(css):
    blocks = re.findall(r"@keyframes[^{]+\{(.*?)\n\}", css, re.DOTALL)
    assert blocks, "expected at least one keyframes block"
    for block in blocks:
        properties = set(re.findall(r"([a-z-]+)\s*:", block))
        assert properties <= {"opacity", "transform"}, properties

def test_benchmark_explorer_budgets_match_targets_config(parser):
    from weightless.task_schema import load_targets_config

    targets = load_targets_config()
    assert len(parser.tier_buttons) == len(targets.tiers)
    for button in parser.tier_buttons:
        tier = targets.tiers[button["data-tier"]]
        envelope = tier.memory_envelope
        thresholds = tier.benchmark_thresholds
        assert float(button["data-ram"]) == envelope.ram_gb
        assert float(button["data-vram"]) == envelope.vram_gb
        assert float(button["data-storage"]) == envelope.storage_gb
        assert float(button["data-accuracy"]) == thresholds.min_task_accuracy
        assert float(button["data-p95"]) == thresholds.max_p95_latency_ms
        assert float(button["data-drop"]) == thresholds.max_tokens_per_second_drop_pct
        assert button["aria-pressed"] in {"true", "false"}


def test_student_picker_matches_registry(parser):
    from weightless.task_schema import load_student_registry

    registry = load_student_registry()
    by_id = {entry.model_id: entry for entry in registry.students.values()}
    assert len(parser.student_buttons) == len(by_id)
    for button in parser.student_buttons:
        entry = by_id[button["data-model"]]
        assert float(button["data-params"]) == entry.params_b
        assert button["data-family"] == entry.family
        assert int(button["data-seq"]) == entry.max_seq_len


def test_comparison_controls_are_wired():
    script = (SITE_DIR / "main.js").read_text(encoding="utf-8")
    for hook in ("data-explorer", "data-student-picker", "aria-pressed"):
        assert hook in script


def test_results_payload_is_wired_into_the_site(parser):
    assert "data/benchmarks.js" in parser.asset_refs
    script = (SITE_DIR / "main.js").read_text(encoding="utf-8")
    for hook in (
        "window.weightlessResults",
        "[data-tier-chart]",
        "[data-candidate-table]",
        "[data-tier-table]",
        "[data-machine]",
        "gguf_files",
        "ingestion",
    ):
        assert hook in script
    payload = json.loads(
        (SITE_DIR / "data" / "benchmarks.json").read_text(encoding="utf-8")
    )
    assert payload["schema_version"] == 1
    assert payload["status"] in {"sample", "smoke", "synced"}
    assert payload["tiers"]


def test_site_has_no_external_assets(parser):
    assert parser.asset_refs
    assert all(
        not ref.startswith(("http://", "https://", "//"))
        for ref in parser.asset_refs
    )


def test_task_explorer_is_wired_and_complete(parser):
    assert "data/task_examples.js" in parser.asset_refs
    html = INDEX.read_text(encoding="utf-8")
    for tier in ("tier0_local_rig", "tier1_constrained_cpu", "tier2_extreme_edge"):
        assert f'data-example-tier="{tier}"' in html
    script = (SITE_DIR / "main.js").read_text(encoding="utf-8")
    for hook in (
        "weightlessTaskExamples",
        "[data-example-cases]",
        "[data-example-tier]",
    ):
        assert hook in script

    text = (SITE_DIR / "data" / "task_examples.js").read_text(encoding="utf-8")
    payload = json.loads(text[text.index("{") : text.rindex("}") + 1])
    assert payload["status"] == "sample"
    assert set(payload["tasks"]) == {"cli_helper", "json_formatter", "regex_builder", "sql_query"}
    for task in payload["tasks"].values():
        assert task["cases"]
        for case in task["cases"]:
            for field in ("prompt", "expected", "distilled", "baseline"):
                assert case[field]
