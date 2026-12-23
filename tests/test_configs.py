"""Offline smoke tests: the declarative YAML configs must stay well-formed."""

from pathlib import Path

import pytest
import yaml

from weightless.task_schema import load_teacher_config, task_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
REQUIRED_TIERS = {"tier0_local_rig", "tier1_constrained_cpu", "tier2_extreme_edge"}


@pytest.fixture(scope="module")
def targets():
    return yaml.safe_load((CONFIGS / "targets.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cli_helper():
    return yaml.safe_load(
        (CONFIGS / "tasks" / "cli_helper.yaml").read_text(encoding="utf-8")
    )


def test_targets_define_all_hardware_tiers(targets):
    assert REQUIRED_TIERS <= set(targets["tiers"])


def test_task_limits_loads_a_shipped_task():
    rules = task_limits("cli_helper")

    assert rules is not None
    assert rules.max_chars == 240


def test_task_limits_refuses_a_path_shaped_task_name():
    with pytest.raises(ValueError, match="unsafe task name"):
        task_limits("..\\..\\secret")


@pytest.mark.parametrize("tier_name", sorted(REQUIRED_TIERS))
def test_each_tier_has_memory_runtime_and_thresholds(targets, tier_name):
    tier = targets["tiers"][tier_name]
    assert set(tier["memory_envelope"]) >= {"ram_gb", "vram_gb", "storage_gb"}
    assert set(tier["target_runtime"]) >= {"name", "quantization", "fallback"}
    thresholds = tier["benchmark_thresholds"]
    assert 0 <= thresholds["min_task_accuracy"] <= 1
    assert thresholds["max_p95_latency_ms"] > 0


def test_tier_p95_budgets_match_the_documented_envelopes(targets):
    budgets = {
        name: tier["benchmark_thresholds"]["max_p95_latency_ms"]
        for name, tier in targets["tiers"].items()
    }

    assert budgets == {
        "tier0_ryzen5900x_32gb_8gbvram": 1500,
        "tier0_local_rig": 1500,
        "tier1_constrained_cpu": 4000,
        "tier2_extreme_edge": 10000,
    }


def test_tier_memory_envelopes_match_the_documented_hardware(targets):
    envelopes = {
        name: tuple(tier["memory_envelope"][key] for key in ("ram_gb", "vram_gb", "storage_gb"))
        for name, tier in targets["tiers"].items()
    }

    assert envelopes == {
        "tier0_ryzen5900x_32gb_8gbvram": (32, 8, 200),
        "tier0_local_rig": (32, 8, 20),
        "tier1_constrained_cpu": (2, 0, 1),
        "tier2_extreme_edge": (0.5, 0, 0.1),
    }


def test_router_quants_have_export_profiles():
    from scripts.export_quant import QUANT_COMMANDS
    from weightless.router import QUANT_SUFFIX, QUANTS

    for quant in QUANTS:
        assert QUANT_SUFFIX[quant] in QUANT_COMMANDS, quant


def test_variant_names_agree_across_modules():
    from scripts import release_site_benchmarks as rsb
    from scripts import run_eval_parity_check as rep
    from scripts import run_live_quant_build as rlb
    from scripts import sync_quant_site_results as sqs

    variants = {
        tuple(rsb.QUANTS),
        tuple(rep.VARIANTS),
        tuple(rlb.VARIANTS),
        tuple(sqs.VARIANTS),
    }

    assert len(variants) == 1
    assert set(sqs.CANONICAL) == set(rsb.QUANTS)


def test_the_profiler_tasks_are_the_runtime_tasks():
    from scripts.profile_quants import TASKS as profile_tasks
    from weightless.guardrails import TASKS as runtime_tasks

    assert tuple(profile_tasks) == tuple(runtime_tasks)


@pytest.mark.parametrize(
    ("name", "keyword"),
    [
        ("cli_helper", "command"),
        ("json_formatter", "JSON"),
        ("regex_builder", "regular expression"),
    ],
)
def test_each_teacher_template_describes_its_own_task(name, keyword):
    from weightless.task_schema import load_task_config

    config = load_task_config(CONFIGS / "tasks" / f"{name}.yaml")

    assert keyword.casefold() in config.teacher_prompt_template.casefold()
    assert "{prompt}" in config.teacher_prompt_template


def test_workstation_tier_records_cpu_and_memory(targets):
    tier = targets["tiers"]["tier0_ryzen5900x_32gb_8gbvram"]
    assert tier["hardware"]["cpu_cores"] == 12
    assert tier["hardware"]["cpu_threads"] == 24
    assert tier["memory_envelope"]["ram_gb"] == 32
    assert tier["memory_envelope"]["vram_gb"] == 8


def test_constrained_tier_memory_ceilings(targets):
    assert targets["tiers"]["tier1_constrained_cpu"]["memory_envelope"]["ram_gb"] == 2
    assert targets["tiers"]["tier2_extreme_edge"]["memory_envelope"]["ram_gb"] == 0.5


def test_teacher_config_defaults_are_local_and_conservative():
    teacher = load_teacher_config()
    assert teacher.endpoint == "http://localhost:11434"
    assert teacher.model == "qwen3.8:27b"
    assert teacher.num_ctx == 2048
    assert teacher.max_tokens == 192
    assert teacher.temperature == pytest.approx(0.7)
    assert teacher.top_p == pytest.approx(0.8)


def test_teacher_endpoint_is_loopback_and_carries_no_api_key():
    from weightless.task_schema import is_local_endpoint

    teacher = load_teacher_config()

    assert is_local_endpoint(teacher.endpoint)
    assert not is_local_endpoint("http://192.168.1.10:11434")
    assert not is_local_endpoint("")
    fields = set(type(teacher).model_fields)
    assert not {"api_key", "api_token", "token", "secret"} & fields
    assert teacher.top_k == 20
    assert teacher.presence_penalty == pytest.approx(1.5)
    assert teacher.checkpoint_every == 25
    assert teacher.think_strip is True
    assert teacher.storage.datasets_dir == Path("data")
    assert teacher.storage.checkpoints_dir == Path("runs")


def test_teacher_config_rejects_remote_endpoint(tmp_path):
    path = tmp_path / "teacher.yaml"
    path.write_text(
        "endpoint: https://api.example.com/v1\n"
        "model: qwen2.5-coder:32b\n"
        "num_ctx: 2048\n"
        "temperature: 0.2\n"
        "checkpoint_every: 25\n"
        "seed: 42\n"
        "storage:\n"
        "  datasets_dir: data\n"
        "  checkpoints_dir: runs\n"
        "  artifacts_dir: artifacts\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="local-first"):
        load_teacher_config(path)


def test_targets_defaults_are_local_first(targets):
    endpoints = targets["defaults"]["local_endpoints"]
    assert endpoints
    assert all("localhost" in url or "127.0.0.1" in url for url in endpoints)


def test_cli_helper_has_prompt_and_seed_prompts(cli_helper):
    assert cli_helper["task_id"] == "cli_helper_v1"
    assert "{prompt}" in cli_helper["teacher_prompt_template"]
    assert len(cli_helper["seed_prompts"]) >= 5


def test_cli_helper_validation_rules_are_deterministic(cli_helper):
    rules = cli_helper["validation"]
    assert rules["single_line"] is True
    assert rules["forbid_backticks"] is True
    assert rules["max_chars"] > 0
    assert rules["blocked_substrings"]
    assert rules["allowed_first_tokens"]
    assert len(set(rules["allowed_first_tokens"])) == len(rules["allowed_first_tokens"])

def test_student_registry_loads_compact_models():
    from weightless.task_schema import load_student_registry

    registry = load_student_registry()
    assert registry.default in registry.students
    assert {"qwen2.5-0.5b-instruct", "smollm2-360m-instruct", "qwen3.5-0.8b"} <= set(
        registry.students
    )
    for entry in registry.students.values():
        assert entry.params_b < 1.0
        assert entry.model_id
        assert entry.max_seq_len > 0


def test_student_registry_rejects_unknown_default(tmp_path):
    from weightless.task_schema import load_student_registry

    path = tmp_path / "student.yaml"
    path.write_text(
        "default: missing\n"
        "students:\n"
        "  tiny:\n"
        "    model_id: org/tiny\n"
        "    params_b: 0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not defined in students"):
        load_student_registry(path)

def test_local_endpoint_validation_rejects_lookalike_hosts():
    from weightless.task_schema import TargetsDefaults, TeacherConfig

    bad_endpoints = [
        "http://localhost.evil.example/v1",
        "http://127.0.0.1.evil.example/v1",
        "http://notlocalhost:11434",
    ]
    for endpoint in bad_endpoints:
        with pytest.raises(ValueError, match="local-first"):
            TargetsDefaults(
                local_endpoints=[endpoint], seed=1, benchmark_splits=["smoke"]
            )
        with pytest.raises(ValueError, match="local-first"):
            TeacherConfig(
                endpoint=endpoint,
                model="m",
                num_ctx=2048,
                temperature=0.2,
                checkpoint_every=25,
                seed=42,
                storage={
                    "datasets_dir": "data",
                    "checkpoints_dir": "runs",
                    "artifacts_dir": "artifacts",
                },
            )


def test_local_endpoint_validation_accepts_loopback_hosts():
    from weightless.task_schema import TargetsDefaults, TeacherConfig

    for endpoint in (
        "http://localhost:11434",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:11434/v1",
    ):
        defaults = TargetsDefaults(
            local_endpoints=[endpoint], seed=1, benchmark_splits=["smoke"]
        )
        assert defaults.local_endpoints == [endpoint]
        teacher = TeacherConfig(
            endpoint=endpoint,
            model="m",
            num_ctx=2048,
            temperature=0.2,
            checkpoint_every=25,
            seed=42,
            storage={
                "datasets_dir": "data",
                "checkpoints_dir": "runs",
                "artifacts_dir": "artifacts",
            },
        )
        assert teacher.endpoint == endpoint

def test_heavy_storage_defaults_point_at_d(monkeypatch):
    from scripts import profile_quants as pq
    from scripts import run_live_quant_build as rlb
    from scripts import run_multitask_distill as rmd
    from weightless import router

    monkeypatch.delenv("WEIGHTLESS_HOME", raising=False)
    monkeypatch.delenv("WEIGHTLESS_OLLAMA", raising=False)

    assert pq.DEFAULT_MODEL_DIR == Path(r"D:\Weightless\v0.1.0")
    assert rmd.DEFAULT_WORK_DIR == Path(r"D:\Weightless\v0.1.0")
    assert rmd.DEFAULT_OLLAMA_DIR == Path(r"D:\OllamaModels")
    assert rlb.DEFAULT_WORK_DIR == Path(r"D:\Weightless\v0.1.0")
    assert rlb.DEFAULT_OLLAMA_DIR == Path(r"D:\OllamaModels")
    assert router.WeightlessRouter().home == Path(router.DEFAULT_HOME)
    assert router.WeightlessRouter().ollama == router.DEFAULT_OLLAMA


def test_pyproject_readme_is_the_public_readme():
    import tomllib

    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert metadata["readme"] == "README.md"


def test_script_tier_lists_follow_the_targets_config(targets):
    from scripts import release_site_benchmarks as rsb
    from scripts import sync_quant_site_results as sqsr

    expected = tuple(targets["tiers"])
    assert rsb.TIERS == expected
    assert sqsr.TIERS == expected


def test_the_runtime_shell_rules_match_the_cli_task_config(cli_helper):
    from weightless import guardrails

    validation = cli_helper["validation"]
    assert set(guardrails.ALLOWED_FIRST_TOKENS) == set(
        validation["allowed_first_tokens"]
    )
    assert tuple(guardrails.BLOCKED_SUBSTRINGS) == tuple(
        validation["blocked_substrings"]
    )


def test_every_registered_student_is_sub_1b():
    from weightless.task_schema import load_student_registry

    registry = load_student_registry()

    assert registry.students
    assert all(entry.params_b < 1.0 for entry in registry.students.values())


def test_json_required_keys_all_have_declared_types():
    from weightless.task_schema import load_task_config

    validation = load_task_config(CONFIGS / "tasks" / "json_formatter.yaml").validation

    # A required key with no declared type would silently skip type checking.
    assert set(validation.required_keys) == set(validation.key_types)
    assert validation.allow_extra_keys is False


def test_regex_config_cases_hold_for_every_golden_pattern():
    import re

    from scripts.eval_model import load_golden_rows
    from weightless.task_schema import load_task_config

    validation = load_task_config(CONFIGS / "tasks" / "regex_builder.yaml").validation
    rows = load_golden_rows(
        REPO_ROOT / "tests" / "fixtures" / "golden" / "regex_builder.jsonl"
    )

    assert rows
    for row in rows:
        pattern = re.compile(row["response"])
        for case in validation.test_cases:
            assert bool(pattern.search(case.input)) is case.match, (
                row["response"],
                case.input,
            )


def test_shell_rule_lists_have_no_case_duplicates(cli_helper):
    validation = cli_helper["validation"]

    for name in ("allowed_first_tokens", "blocked_substrings"):
        values = [item.casefold() for item in validation[name]]
        assert len(values) == len(set(values)), name


@pytest.mark.parametrize(
    "body",
    [
        "    model_id: org/tiny\n    params_b: 0\n",
        "    model_id: org/tiny\n    params_b: 0.1\n    max_seq_len: 0\n",
        "    model_id: ''\n    params_b: 0.1\n",
    ],
)
def test_student_entries_reject_invalid_values(tmp_path, body):
    from weightless.task_schema import load_student_registry

    path = tmp_path / "student.yaml"
    path.write_text("default: tiny\nstudents:\n  tiny:\n" + body, encoding="utf-8")

    with pytest.raises(ValueError):
        load_student_registry(path)


def test_tighter_tiers_have_looser_gates():
    from weightless.task_schema import load_targets_config

    ordered = sorted(
        load_targets_config().tiers.values(),
        key=lambda tier: tier.memory_envelope.ram_gb,
    )

    accuracies = [tier.benchmark_thresholds.min_task_accuracy for tier in ordered]
    latencies = [tier.benchmark_thresholds.max_p95_latency_ms for tier in ordered]

    assert accuracies == sorted(accuracies)
    assert latencies == sorted(latencies, reverse=True)


def test_teacher_config_locks_the_runtime_defaults():
    teacher = load_teacher_config()

    assert teacher.enable_thinking is False
    assert teacher.think_strip is True
    assert teacher.checkpoint_every == 25
    assert teacher.seed == 42
    assert teacher.timeout_sec == 180
