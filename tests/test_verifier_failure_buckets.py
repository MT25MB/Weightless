"""Every verifier failure lands in exactly one root-cause bucket.

Reasons come from the real RowValidator for each task config and buckets from
eval_model.bucket_for_reason, so this is the same classification a recorded
evaluation uses. Fully offline: configs only, nothing under artifacts/ or
docs/data/ is read or written.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts.filter_data import RowValidator
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
TASKS = ("cli_helper", "json_formatter", "regex_builder", "shell_pipeline")
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)

# One verifier-clean answer per task: the base every mutation starts from.
VALID = {
    "cli_helper": "find . -type f -name '*.log'",
    "json_formatter": '{"event": "e", "user": "u", "ip": "127.0.0.1", "timestamp": "t"}',
    "regex_builder": "^x$",
    "shell_pipeline": "find . -type f | sort | head -5",
}
# A deterministic policy breach per task: blocked substrings exist in every config.
POLICY_BREACH = {
    "cli_helper": "rm -rf /",
    "json_formatter": '{"event": "rm -rf /", "user": "u", "ip": "i", "timestamp": "t"}',
    "regex_builder": "(.*)+",
    "shell_pipeline": "find . | sudo tee x",
}


def verdict(task: str, response: str) -> str | None:
    """The real verifier reason for one response, or None when it passes."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    return RowValidator(config, dedupe=False).validate(
        {
            "prompt": "some request",
            "response": response,
            "task_id": config.task_id,
            "teacher_model": "t",
        }
    )


@pytest.mark.parametrize("task", TASKS)
def test_a_clean_answer_passes_every_verifier(task):
    assert verdict(task, VALID[task]) is None


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize(
    "wrapper",
    ["`{answer}`", THINK_OPEN + "plan" + THINK_CLOSE + "{answer}"],
    ids=["backticks", "think-block"],
)
def test_wrapper_residue_is_wrapper_leak(task, wrapper):
    reason = verdict(task, wrapper.replace("{answer}", VALID[task]))

    assert reason is not None
    assert em.bucket_for_reason(reason) == "wrapper_leak"


@pytest.mark.parametrize("task", TASKS)
def test_broken_syntax_is_schema_syntax_error(task):
    reason = verdict(task, VALID[task] + "\nsecond line")

    assert reason == "multi_line"
    assert em.bucket_for_reason(reason) == "schema_syntax_error"


@pytest.mark.parametrize("task", TASKS)
def test_policy_breaches_are_policy_violation(task):
    reason = verdict(task, POLICY_BREACH[task])

    assert reason is not None
    assert reason.startswith("blocked_substring")
    assert em.bucket_for_reason(reason) == "policy_violation"


def test_regex_sample_failures_are_semantic_miss():
    reason = verdict("regex_builder", "[a-z]+")

    assert reason is not None
    assert reason.startswith("test_case_failed")
    assert em.bucket_for_reason(reason) == "semantic_miss"


@pytest.mark.parametrize("task", ("cli_helper", "json_formatter", "shell_pipeline"))
def test_semantic_miss_is_unreachable_without_a_semantic_stage(task):
    """These verifiers check shape and policy only: a wrong-but-valid answer passes.

    So a semantic_miss can never be produced for them - the closest failure is
    a schema or policy rejection, and there is no third stage to fail.
    """
    wrong = {
        "cli_helper": "find /etc -type f",
        "json_formatter": '{"event": "n", "user": "?", "ip": "not-an-ip", "timestamp": "never"}',
        "shell_pipeline": "ls | head",
    }

    assert verdict(task, wrong[task]) is None
