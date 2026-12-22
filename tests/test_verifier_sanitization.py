"""Regression tests: stripping runs before every deterministic verifier.

Covers the three task contracts against their YAML configs across
scripts/eval_model.py, scripts/filter_data.py and scripts/bench_targets.py.
Fully offline: stub predictors, injected clock, no network or model server.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import bench_targets as bt
from scripts import eval_model as em
from scripts import filter_data as fd
from weightless.guardrails import strip_reasoning
from weightless.task_schema import load_targets_config, load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)

ANSWERS = {
    "cli_helper": "find . -name '*.log'",
    "json_formatter": '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}',
    "regex_builder": r"[a-z]+@[a-z]+\.[a-z]+",
}
MARKERS = ["```", "```json", "```bash", "```sh"]


def make_row(config, response: str) -> dict:
    return {
        "prompt": "some request",
        "response": response,
        "task_id": config.task_id,
        "teacher_model": "t",
    }


@pytest.fixture(params=sorted(ANSWERS))
def task(request) -> str:
    return request.param


@pytest.fixture
def config(task):
    return load_task_config(TASKS_DIR / f"{task}.yaml")


@pytest.mark.parametrize("marker", MARKERS)
def test_filter_rejects_raw_fences_and_eval_accepts_after_strip(config, task, marker):
    raw = marker + "\n" + ANSWERS[task] + "\n```"
    validator = fd.RowValidator(config, dedupe=False)

    assert validator.validate(make_row(config, raw)) is not None
    assert validator.validate(make_row(config, em.prepare_prediction(raw))) is None


@pytest.mark.parametrize(
    "noisy",
    [
        THINK_OPEN + "a " + THINK_OPEN + "b" + THINK_CLOSE + " c" + THINK_CLOSE,
        THINK_OPEN + "a" + chr(60) + "/thinking" + "tail" + THINK_CLOSE,
        THINK_OPEN[0:-1] + ' a="1">x' + THINK_CLOSE,
        "  " + chr(10) + "  " + THINK_OPEN + "multi" + chr(10) + "line" + chr(10) + THINK_CLOSE + "  ",
    ],
)
def test_malformed_think_variants_are_stripped(task, noisy):
    assert strip_reasoning(noisy + " " + ANSWERS[task]) == ANSWERS[task]


def test_an_unclosed_think_block_after_the_answer_is_stripped(task):
    assert strip_reasoning(ANSWERS[task] + " " + THINK_OPEN + "never closed") == ANSWERS[task]


@pytest.mark.parametrize("break_char", ["\n", "\r"])
def test_line_breaks_are_rejected_after_strip(config, task, break_char):
    validator = fd.RowValidator(config, dedupe=False)
    stripped = em.prepare_prediction(ANSWERS[task] + break_char + "tail")

    assert validator.validate(make_row(config, stripped)) == "multi_line"


REJECTIONS = [
    ("cli_helper", "find ." + chr(10) + "rm /tmp/x", "multi_line"),
    ("cli_helper", "rm -rf /", "blocked_substring"),
    ("cli_helper", "frobnicate --help", "disallowed_first_token"),
    ("cli_helper", "find . `", "backtick"),
    ("json_formatter", '{"event": "e"}', "missing_key"),
    ("json_formatter", '{"event": "e", "user": "u", "ip": "i", "timestamp": "t", "x": 1}', "extra_key"),
    ("json_formatter", "[1, 2]", "json_not_object"),
    ("json_formatter", '{"event": 1, "user": "u", "ip": "i", "timestamp": "t"}', "wrong_type"),
    ("regex_builder", "([a-z", "invalid_regex"),
    ("regex_builder", r"\d+", "test_case_failed"),
    ("regex_builder", "(a+)+$", "catastrophic_backtracking"),
]


@pytest.mark.parametrize(("task_name", "response", "reason"), REJECTIONS)
def test_verifier_rejections(task_name, response, reason):
    config = load_task_config(TASKS_DIR / f"{task_name}.yaml")
    validator = fd.RowValidator(config, dedupe=False)

    verdict = validator.validate(make_row(config, response))

    assert verdict is not None
    assert verdict.startswith(reason)


def test_bench_tier_scores_noisy_predictions_as_their_stripped_answer(config, task):
    tier = load_targets_config().tiers["tier0_local_rig"]
    noisy = THINK_OPEN + "plan" + THINK_CLOSE + "\n```bash\n" + ANSWERS[task] + "\n```"

    result = bt.benchmark_tier(
        "tier0_local_rig",
        tier,
        config,
        [make_row(config, ANSWERS[task])],
        lambda prompt: noisy,
        artifact_bytes=1024,
        peak_rss_bytes=1024**2,
        clock=lambda: 0.0,
    )

    assert result.verifier_pass_rate == 1.0
    assert result.passed


def test_pending_ledger_rows_carry_no_metrics():
    payload = json.loads((REPO_ROOT / "docs" / "data" / "benchmarks.json").read_text(encoding="utf-8"))
    pending = [row for row in payload["tiers"] if row["measured"] is False]

    assert {row["tier"] for row in pending} >= {"tier1_constrained_cpu", "tier2_extreme_edge"}
    for row in pending:
        for field, value in row.items():
            # budgets are the tier's configured envelope from targets.yaml,
            # not a measurement.
            if field in {"tier", "description", "measured", "budgets"}:
                continue
            assert value is None, f"{row['tier']} has a fabricated {field}"


WRAPPER_CORPUS = (
    THINK_OPEN + "a " + THINK_OPEN + "b" + THINK_CLOSE + " c" + THINK_CLOSE + "\nfind . -type f",
    THINK_OPEN + "plan" + THINK_CLOSE + "\n```bash\nfind . -type f\n```",
    "```json\n" + json.dumps({"a": 1}) + "\n```",
    "```sql\nSELECT 1\n```",
    "```sh\n" + THINK_OPEN + "x" + THINK_CLOSE + "ls | head\n```",
    THINK_OPEN + "unclosed\nfind . | head",
    "`find . | head`",
    "line\r\nwith\rCRLF and " + THINK_OPEN + "t" + THINK_CLOSE,
    "```find . -type f```",
)


@pytest.mark.parametrize("raw", WRAPPER_CORPUS)
def test_stripping_is_deterministic_and_idempotent(raw):
    once = strip_reasoning(raw)

    assert once == strip_reasoning(raw)
    assert strip_reasoning(once) == once
    assert THINK_OPEN not in once
    assert THINK_CLOSE not in once
