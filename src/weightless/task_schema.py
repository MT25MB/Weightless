"""Typed, validated views of the YAML configs used by Weightless.

Loaders are filesystem-only: no network calls, no API keys, no GPU required.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_CONFIG_PATH = REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml"
DEFAULT_TARGETS_CONFIG_PATH = REPO_ROOT / "configs" / "targets.yaml"
DEFAULT_TEACHER_CONFIG_PATH = REPO_ROOT / "configs" / "teacher.yaml"
DEFAULT_STUDENT_CONFIG_PATH = REPO_ROOT / "configs" / "student.yaml"


class ConfigError(ValueError):
    """Raised when a config file is missing, malformed, or fails validation."""


LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local_endpoint(endpoint: str) -> bool:
    """True only for loopback hosts, checked by parsed hostname (not substring)."""
    try:
        hostname = urlparse(endpoint).hostname
    except ValueError:
        return False
    return hostname is not None and hostname.casefold() in LOOPBACK_HOSTS


def _read_mapping(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"expected a YAML mapping in {config_path}")
    return data


class StrictModel(BaseModel):
    """Reject unknown keys so config typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


JSON_VALUE_TYPES = {"str", "int", "float", "bool", "list", "dict", "null"}


class RegexTestCase(StrictModel):
    """One input the pattern must match or must not match."""

    input: str
    match: bool


class ValidationRules(StrictModel):
    """Rules shared by every task, plus per-type fields.

    Shell tasks use allowed_first_tokens. JSON tasks use required_keys,
    key_types and allow_extra_keys. Regex tasks use test_cases. All share
    the format and safety checks.
    """

    single_line: bool
    max_chars: int = Field(gt=0)
    forbid_backticks: bool
    forbid_markdown: bool = False
    blocked_substrings: list[str] = Field(default_factory=list)
    allowed_first_tokens: list[str] = Field(default_factory=list)
    required_keys: list[str] = Field(default_factory=list)
    key_types: dict[str, str] = Field(default_factory=dict)
    allow_extra_keys: bool = True
    test_cases: list[RegexTestCase] = Field(default_factory=list)

    @field_validator("blocked_substrings", "allowed_first_tokens", "required_keys")
    @classmethod
    def _no_blank_rules(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("rule lists cannot contain empty values")
        return value

    @field_validator("key_types")
    @classmethod
    def _known_json_types(cls, value: dict[str, str]) -> dict[str, str]:
        unknown = sorted(set(value.values()) - JSON_VALUE_TYPES)
        if unknown:
            raise ValueError(f"unsupported key types: {unknown}")
        return value


class TaskConfig(StrictModel):
    task_id: str = Field(min_length=1)
    name: str
    description: str
    # "shell" keeps cli_helper.yaml working unchanged; "json", "regex",
    # "sql" and "shell_pipeline" select their own response checkers.
    task_type: Literal["shell", "json", "regex", "sql", "shell_pipeline", "identity"] = "shell"
    teacher_prompt_template: str
    seed_prompts: list[str] = Field(min_length=1)
    prompt_variation_templates: list[str] = Field(
        default_factory=lambda: ["{prompt}"], min_length=1
    )
    validation: ValidationRules

    @model_validator(mode="after")
    def _rules_match_task_type(self) -> TaskConfig:
        if self.task_type == "shell":
            if not self.validation.allowed_first_tokens:
                raise ValueError("shell tasks need validation.allowed_first_tokens")
        elif self.task_type == "sql":
            if not self.validation.allowed_first_tokens:
                raise ValueError("sql tasks need validation.allowed_first_tokens")
        elif self.task_type == "shell_pipeline":
            if not self.validation.allowed_first_tokens:
                raise ValueError("shell_pipeline tasks need validation.allowed_first_tokens")
        elif self.task_type == "json":
            if not self.validation.required_keys:
                raise ValueError("json tasks need validation.required_keys")
            unknown = sorted(set(self.validation.key_types) - set(self.validation.required_keys))
            if unknown:
                raise ValueError(
                    f"key_types references keys missing from required_keys: {unknown}"
                )
        elif self.task_type == "identity":
            if not self.validation.required_keys:
                raise ValueError("identity tasks need validation.required_keys")
            unknown = sorted(set(self.validation.key_types) - set(self.validation.required_keys))
            if unknown:
                raise ValueError(
                    f"key_types references keys missing from required_keys: {unknown}"
                )
        elif not self.validation.test_cases:
            raise ValueError("regex tasks need validation.test_cases")
        return self

    @field_validator("teacher_prompt_template")
    @classmethod
    def _has_prompt_placeholder(cls, value: str) -> str:
        if "{prompt}" not in value:
            raise ValueError("teacher_prompt_template must contain '{prompt}'")
        return value

    @field_validator("prompt_variation_templates")
    @classmethod
    def _variations_have_placeholder(cls, value: list[str]) -> list[str]:
        if any("{prompt}" not in template for template in value):
            raise ValueError("every prompt variation template must contain '{prompt}'")
        return value


class MemoryEnvelope(StrictModel):
    ram_gb: float = Field(ge=0)
    vram_gb: float = Field(ge=0)
    storage_gb: float = Field(ge=0)


class TargetRuntime(StrictModel):
    name: str = Field(min_length=1)
    quantization: str = Field(min_length=1)
    fallback: str = Field(min_length=1)
    max_model_params_b: float | None = Field(default=None, ge=0)
    max_model_params_m: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _has_size_cap(self) -> TargetRuntime:
        if self.max_model_params_b is None and self.max_model_params_m is None:
            raise ValueError("target_runtime needs max_model_params_b or max_model_params_m")
        return self


class BenchmarkThresholds(StrictModel):
    min_task_accuracy: float = Field(ge=0, le=1)
    max_p95_latency_ms: float = Field(gt=0)
    max_tokens_per_second_drop_pct: float = Field(ge=0)
    min_validation_pass_rate: float = Field(ge=0, le=1)


class HardwareProfile(StrictModel):
    """Optional CPU details for a named workstation tier."""

    cpu_model: str | None = None
    cpu_cores: int | None = Field(default=None, gt=0)
    cpu_threads: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _threads_cover_cores(self) -> HardwareProfile:
        if (
            self.cpu_cores is not None
            and self.cpu_threads is not None
            and self.cpu_threads < self.cpu_cores
        ):
            raise ValueError("cpu_threads must be >= cpu_cores")
        return self


class HardwareTier(StrictModel):
    description: str
    memory_envelope: MemoryEnvelope
    target_runtime: TargetRuntime
    benchmark_thresholds: BenchmarkThresholds
    hardware: HardwareProfile | None = None


class TargetsDefaults(StrictModel):
    local_endpoints: list[str] = Field(min_length=1)
    seed: int
    benchmark_splits: list[str] = Field(min_length=1)

    @field_validator("local_endpoints")
    @classmethod
    def _local_only(cls, value: list[str]) -> list[str]:
        for endpoint in value:
            if not is_local_endpoint(endpoint):
                raise ValueError(f"non-local endpoint violates local-first policy: {endpoint}")
        return value


class TargetsConfig(StrictModel):
    defaults: TargetsDefaults
    tiers: dict[str, HardwareTier] = Field(min_length=1)


class TeacherStorage(StrictModel):
    """Where large datasets, checkpoints and exported artifacts live."""

    datasets_dir: Path
    checkpoints_dir: Path
    artifacts_dir: Path

    @field_validator("datasets_dir", "checkpoints_dir", "artifacts_dir")
    @classmethod
    def _non_empty_path(cls, value: Path) -> Path:
        if not str(value).strip():
            raise ValueError("storage paths cannot be empty")
        return value


class TeacherConfig(StrictModel):
    endpoint: str = Field(min_length=1)
    model: str = Field(min_length=1)
    num_ctx: int = Field(gt=0)
    temperature: float = Field(ge=0, le=2)
    top_p: float = Field(default=0.8, gt=0, le=1)
    top_k: int = Field(default=20, ge=0)
    presence_penalty: float = Field(default=1.5, ge=-2, le=2)
    # Caps the answer length: Ollama num_predict, OpenAI-compatible max_tokens.
    max_tokens: int = Field(default=128, gt=0)
    checkpoint_every: int = Field(gt=0)
    # False asks thinking models for a direct answer; None keeps the default.
    enable_thinking: bool = True
    think_strip: bool = False
    timeout_sec: float = Field(default=120.0, gt=0)
    seed: int
    storage: TeacherStorage

    @field_validator("endpoint")
    @classmethod
    def _local_only(cls, value: str) -> str:
        if not is_local_endpoint(value):
            raise ValueError("non-local teacher endpoint violates local-first policy")
        return value


class StudentEntry(StrictModel):
    """One selectable student model in configs/student.yaml."""

    model_id: str = Field(min_length=1)
    params_b: float = Field(gt=0)
    family: str | None = None
    tier: int = Field(default=1, gt=0)
    max_seq_len: int = Field(default=256, gt=0)
    notes: str | None = None


class StudentRegistry(StrictModel):
    """Named student models, with one default for training."""

    default: str = Field(min_length=1)
    students: dict[str, StudentEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _default_exists(self) -> StudentRegistry:
        if self.default not in self.students:
            raise ValueError(
                f"default student {self.default!r} is not defined in students"
            )
        return self


def load_task_config(path: str | Path = DEFAULT_TASK_CONFIG_PATH) -> TaskConfig:
    """Load and validate a task definition (e.g. cli_helper.yaml)."""
    data = _read_mapping(path)
    try:
        return TaskConfig.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"invalid task config {path}: {exc}") from exc


def load_targets_config(path: str | Path = DEFAULT_TARGETS_CONFIG_PATH) -> TargetsConfig:
    """Load and validate the hardware tier definitions."""
    data = _read_mapping(path)
    try:
        return TargetsConfig.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"invalid targets config {path}: {exc}") from exc


def load_teacher_config(path: str | Path = DEFAULT_TEACHER_CONFIG_PATH) -> TeacherConfig:
    """Load and validate local teacher defaults."""
    data = _read_mapping(path)
    try:
        return TeacherConfig.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"invalid teacher config {path}: {exc}") from exc


def load_student_registry(
    path: str | Path = DEFAULT_STUDENT_CONFIG_PATH,
) -> StudentRegistry:
    """Load and validate the selectable student models."""
    data = _read_mapping(path)
    try:
        return StudentRegistry.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"invalid student registry {path}: {exc}") from exc


TASK_NAME_RE = re.compile(r"^[a-z0-9_]+$")


def task_limits(task: str) -> ValidationRules | None:
    """The shipped task config's deterministic rules, when the file exists.

    An installed wheel may not carry configs/; callers then keep their shape
    and safety checks without the config-driven caps. The task name must be a
    plain identifier: it is joined into a path, so a traversal is refused.
    """
    if not TASK_NAME_RE.match(task):
        raise ValueError(f"unsafe task name: {task!r}")
    path = DEFAULT_TASK_CONFIG_PATH.parent / f"{task}.yaml"
    if not path.is_file():
        return None
    return load_task_config(path).validation
