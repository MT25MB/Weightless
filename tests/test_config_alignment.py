"""Configs, scripts and task schemas must agree with each other."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from scripts import bench_targets as bt
from scripts import eval_model as em
from scripts import export_quant as eq
from scripts import filter_data as fd
from scripts import train_student as ts
from weightless.task_schema import (
    load_student_registry,
    load_targets_config,
    load_task_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIGS = sorted((REPO_ROOT / "configs" / "tasks").glob("*.yaml"))


def test_target_quantizations_are_exportable():
    targets = load_targets_config()
    unsupported = {
        name: tier.target_runtime.quantization
        for name, tier in targets.tiers.items()
        if tier.target_runtime.quantization not in eq.QUANT_COMMANDS
    }

    assert unsupported == {}


@pytest.mark.parametrize("config_path", TASK_CONFIGS, ids=lambda p: p.stem)
def test_task_types_have_checkers(config_path):
    config = load_task_config(config_path)

    assert config.task_type in fd.CHECKERS


def test_student_registry_default_is_sub_1b():
    registry = load_student_registry()
    entry = registry.students[registry.default]

    assert entry.params_b < 1


def test_named_script_entrypoints_build_parsers():
    for module in (fd, ts, eq, em, bt):
        parser = module.build_parser()
        assert isinstance(parser, argparse.ArgumentParser)
        assert parser.prog.endswith(".py")
