#!/usr/bin/env python3
"""Generate (prompt, response) pairs from a local teacher model.

Supports OpenAI-compatible endpoints and Ollama's native API. `--mock` is fully
offline and deterministic; it never opens a network connection.

Usage:
    python scripts/generate_data.py --out data/raw.jsonl --count 20 --mock
    python scripts/generate_data.py --endpoint http://localhost:8000/v1 \
        --model local-teacher --out data/raw.jsonl --count 20 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import normalize_prompt  # noqa: E402
from weightless.task_schema import (  # noqa: E402
    DEFAULT_TASK_CONFIG_PATH,
    DEFAULT_TEACHER_CONFIG_PATH,
    TaskConfig,
    TeacherConfig,
    load_task_config,
    load_teacher_config,
)

DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_MODEL = "local-teacher"
DEFAULT_COUNT = 10
DEFAULT_SEED = 42
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 0.25
DEFAULT_TIMEOUT = 120.0  # a 32B teacher on first token can be slow on CPU offload
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# (keywords in prompt, safe deterministic command) — evaluated in order.
MOCK_RULES = (
    (("log files",), "find . -type f -name '*.log' -size +100M -mtime -7"),
    (("processes", "memory"), "ps aux --sort=-%mem | head -n 10"),
    (("compress", "archive"), "tar --exclude=node_modules -czf archive.tar.gz ./dist"),
    (("todo", "search recursively"), "grep -R --exclude-dir='.*' 'TODO' ./src"),
    (("port", "listening"), "ss -ltnp 'sport = :8080'"),
)
MOCK_FALLBACK = "find . -maxdepth 1 -type f"

# Qwen3 emits chain-of-thought inside think tags. These must be stripped before
# filter_data.py validates the response, otherwise every row fails the
# single-line / first-token rules.
# Tags are built with chr() so angle brackets survive source editing.
_THINK_OPEN = chr(60) + "thinking" + chr(62)
_THINK_CLOSE = chr(60) + "/" + "thinking" + chr(62)
THINK_TAG_RE = re.compile(
    r"\s*" + re.escape(_THINK_OPEN) + r".*?" + re.escape(_THINK_CLOSE) + r"\s*",
    re.DOTALL | re.IGNORECASE,
)


def strip_think_tags(text: str) -> str:
    """Remove Qwen3 think-tag reasoning blocks from model output.

    Qwen3 (and other thinking models) wrap their internal reasoning in
    think tags. The final command is the only part we want as a training
    label, so the block is removed before the deterministic verifier runs.
    """
    return THINK_TAG_RE.sub("", text).strip()


class GenerationError(RuntimeError):
    """Raised when a teacher completion cannot be obtained or parsed."""


class RateLimitError(GenerationError):
    """Retryable throttling/temporary server failure, with optional Retry-After."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def format_teacher_prompt(config: TaskConfig, prompt: str) -> str:
    """Fill the task's teacher_prompt_template with a user prompt."""
    return config.teacher_prompt_template.format(prompt=prompt)


def expand_seed_prompts(seeds: list[str], count: int, seed: int) -> list[str]:
    """Deterministically derive `count` distinct prompts from the seed list."""
    if count < 0:
        raise ValueError("count must be >= 0")
    if not seeds:
        return []
    ordered = random.Random(seed).sample(list(seeds), len(seeds))
    prompts: list[str] = []
    for index in range(count):
        base = ordered[index % len(ordered)]
        variant = index // len(ordered)
        prompts.append(base if variant == 0 else f"{base} [variant {variant}]")
    return prompts


def deterministic_mock_response(prompt: str) -> str:
    """Offline teacher stand-in: a safe, single-line command per prompt type."""
    lowered = prompt.casefold()
    for keywords, response in MOCK_RULES:
        if any(keyword in lowered for keyword in keywords):
            return response
    return MOCK_FALLBACK


def build_request(
    endpoint: str,
    model: str,
    teacher_prompt: str,
    seed: int,
    *,
    num_ctx: int | None = None,
    temperature: float | None = None,
    enable_thinking: bool | None = None,
) -> tuple[str, dict]:
    """Build either an OpenAI-compatible or an Ollama native completion request.

    enable_thinking=False asks for instruct-style output: native Ollama gets
    "think": false, OpenAI-compatible servers get
    chat_template_kwargs.enable_thinking=false. Servers may ignore either key.
    """
    base = endpoint.rstrip("/")
    temp = 0.0 if temperature is None else temperature
    if "/v1" in base or base.endswith("/chat/completions"):
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": teacher_prompt}],
            "temperature": temp,
            "seed": seed,
        }
        if num_ctx is not None:
            payload["num_ctx"] = num_ctx
        if enable_thinking is False:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        url = base if base.endswith("/api/generate") else f"{base}/api/generate"
        options: dict = {"seed": seed, "temperature": temp}
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        payload = {
            "model": model,
            "prompt": teacher_prompt,
            "stream": False,
            "options": options,
        }
        if enable_thinking is False:
            payload["think"] = False
    return url, payload


def request_completion(url: str, payload: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
    """POST a completion request using only the standard library."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8-sig")
    except urllib.error.HTTPError as exc:
        retry_after: float | None = None
        raw_retry = exc.headers.get("Retry-After") if exc.headers else None
        if raw_retry:
            try:
                retry_after = float(raw_retry)
            except ValueError:
                pass
        if exc.code in RETRYABLE_STATUS:
            raise RateLimitError(f"HTTP {exc.code} from {url}", retry_after) from exc
        raise GenerationError(f"HTTP {exc.code} from {url}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise GenerationError(f"network error from {url}: {exc}") from exc
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"non-JSON response from {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise GenerationError(f"unexpected response type from {url}: {type(data).__name__}")
    if "error" in data:
        raise GenerationError(f"server error from {url}: {data['error']}")
    return data


def extract_response(data: dict) -> str:
    """Read the completion text from either supported response shape."""
    try:
        if "choices" in data:
            text = data["choices"][0]["message"]["content"]
        elif "response" in data:
            text = data["response"]
        else:
            raise GenerationError(f"unexpected completion payload: {data!r}")
    except (KeyError, IndexError, TypeError) as exc:
        raise GenerationError(f"unexpected completion payload: {data!r}") from exc
    if not isinstance(text, str):
        raise GenerationError(f"completion content is not text: {type(text).__name__}")
    return text


def clean_response(text: str, *, think_strip: bool = False) -> str:
    """Strip a surrounding markdown fence or stray backticks from a completion.

    When think_strip is set, Qwen3 ... reasoning blocks are removed first so
    only the final command remains for the deterministic verifier.
    """
    text = text.strip()
    if think_strip:
        text = strip_think_tags(text)
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text.strip("`").strip()


def generate_response(
    teacher_prompt: str,
    *,
    mock: bool,
    endpoint: str,
    model: str,
    seed: int,
    request_fn: Callable[[str, dict], dict] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    num_ctx: int | None = None,
    temperature: float | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    think_strip: bool = False,
    enable_thinking: bool | None = None,
) -> str:
    """Return one completion, retrying transient failures with exponential backoff."""
    if mock:
        return clean_response(
            deterministic_mock_response(teacher_prompt), think_strip=think_strip
        )

    # Keep injected request functions two-argument; only the real client takes timeout.
    request_fn = request_fn or (lambda url, payload: request_completion(url, payload, timeout))
    sleep_fn = sleep_fn or time.sleep
    url, payload = build_request(
        endpoint,
        model,
        teacher_prompt,
        seed,
        num_ctx=num_ctx,
        temperature=temperature,
        enable_thinking=enable_thinking,
    )
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = clean_response(
                extract_response(request_fn(url, payload)), think_strip=think_strip
            )
            if not response:
                raise GenerationError("empty completion")
            return response
        except Exception as exc:  # transient network/parse/format failures
            last_error = exc
            if attempt < max_attempts:
                if isinstance(exc, RateLimitError) and exc.retry_after is not None:
                    delay = exc.retry_after
                else:
                    delay = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                sleep_fn(delay)
    raise GenerationError(f"completion failed after {max_attempts} attempts: {last_error}")


def load_existing_prompts(path: Path) -> set[str]:
    """Read normalized prompts already present so runs can resume safely."""
    if not path.is_file():
        return set()
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("prompt"), str):
            seen.add(normalize_prompt(row["prompt"]))
    return seen


@dataclass
class GenerationSummary:
    requested: int
    already_present: int
    generated: int
    failed: int

    def summary_text(self) -> str:
        return (
            f"requested={self.requested} already_present={self.already_present} "
            f"generated={self.generated} failed={self.failed}"
        )


def generate_dataset(
    config: TaskConfig,
    out_path: Path | None,
    count: int,
    seed: int,
    endpoint: str,
    model: str,
    mock: bool = False,
    dry_run: bool = False,
    request_fn: Callable[[str, dict], dict] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    checkpoint_every: int = 0,
    num_ctx: int | None = None,
    temperature: float | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    think_strip: bool = False,
    enable_thinking: bool | None = None,
    progress_fn: Callable[[str], None] | None = None,
) -> GenerationSummary:
    """Append new rows to out_path, skipping prompts already present there."""
    prompts = expand_seed_prompts(config.seed_prompts, count, seed)
    existing = load_existing_prompts(out_path) if out_path is not None else set()
    pending = [prompt for prompt in prompts if normalize_prompt(prompt) not in existing]
    summary = GenerationSummary(
        requested=count,
        already_present=len(prompts) - len(pending),
        generated=0,
        failed=0,
    )
    if dry_run:
        return summary

    handle = None
    last_prompt: str | None = None
    started = time.perf_counter()
    tokens = 0
    log_every = checkpoint_every or 10
    reporter = progress_fn or print

    def write_checkpoint() -> None:
        if out_path is not None and summary.generated:
            checkpoint = out_path.with_name(out_path.name + ".checkpoint.json")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(
                json.dumps(
                    {
                        "rows_written": summary.generated,
                        "last_prompt": last_prompt,
                        "model": model,
                        "seed": seed,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    try:
        for prompt in pending:
            teacher_prompt = format_teacher_prompt(config, prompt)
            try:
                response = generate_response(
                    teacher_prompt,
                    mock=mock,
                    endpoint=endpoint,
                    model=model,
                    seed=seed,
                    request_fn=request_fn,
                    sleep_fn=sleep_fn,
                    num_ctx=num_ctx,
                    temperature=temperature,
                    timeout=timeout,
                    think_strip=think_strip,
                    enable_thinking=enable_thinking,
                )
            except GenerationError as exc:
                summary.failed += 1
                print(f"warning: skipped {prompt!r}: {exc}", file=sys.stderr)
                continue

            row = {
                "task_id": config.task_id,
                "teacher_model": model,
                "prompt": prompt,
                "response": response,
            }
            if handle is None:
                assert out_path is not None
                out_path.parent.mkdir(parents=True, exist_ok=True)
                handle = out_path.open("a", encoding="utf-8", newline="\n")
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()  # survive interruption; each row is a resume point
            last_prompt = prompt
            summary.generated += 1
            tokens += max(1, len(response.split()))
            if checkpoint_every and summary.generated % checkpoint_every == 0:
                write_checkpoint()
            if not mock and (
                summary.generated % log_every == 0
                or summary.generated == len(pending)
            ):
                elapsed = max(time.perf_counter() - started, 1e-9)
                rate = tokens / elapsed
                eta = (len(pending) - summary.generated) * elapsed / summary.generated
                reporter(
                    f"progress: {summary.generated}/{len(pending)} rows, "
                    f"{rate:.1f} tok/s, eta {eta:.0f}s"
                )
    finally:
        if handle is not None:
            handle.close()
        # Already-written rows stay on disk even on timeout, interruption or failure.
        write_checkpoint()
    return summary


@dataclass
class ResolvedSettings:
    endpoint: str
    model: str
    seed: int


def resolve_storage_path(path: Path) -> Path:
    """Relative storage paths from teacher.yaml are anchored at the repo root."""
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_settings(args: argparse.Namespace, teacher: TeacherConfig) -> ResolvedSettings:
    """CLI flags override local teacher.yaml defaults."""
    return ResolvedSettings(
        endpoint=args.endpoint or teacher.endpoint,
        model=args.model or teacher.model,
        seed=teacher.seed if args.seed is None else args.seed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate teacher responses for task seed prompts (local endpoints only)."
    )
    parser.add_argument("--endpoint", default=None, help="override teacher.yaml endpoint")
    parser.add_argument("--model", default=None, help="override teacher.yaml model")
    parser.add_argument("--teacher-config", type=Path, default=DEFAULT_TEACHER_CONFIG_PATH, help="local teacher YAML")
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG_PATH, help="task YAML")
    parser.add_argument("--out", type=Path, help="JSONL file to append generated rows to")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="total number of prompts requested")
    parser.add_argument("--seed", type=int, default=None, help="override teacher.yaml seed")
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"per-request timeout seconds (default: {DEFAULT_TIMEOUT:.0f})",
    )
    parser.add_argument("--dry-run", action="store_true", help="report the work without writing files")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="use deterministic offline responses; never open a network connection",
    )
    parser.add_argument(
        "--think-strip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="strip reasoning blocks before validation (default: teacher.yaml think_strip)",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ask the teacher for reasoning blocks (default: teacher.yaml enable_thinking)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.count < 0:
        parser.error("--count must be >= 0")
    if not args.dry_run and args.out is None:
        parser.error("--out is required unless --dry-run is set")

    config = load_task_config(args.task_config)
    teacher = load_teacher_config(args.teacher_config)
    settings = resolve_settings(args, teacher)
    out_path = args.out
    if out_path is None and not args.dry_run:
        out_path = resolve_storage_path(teacher.storage.datasets_dir) / "raw.jsonl"

    summary = generate_dataset(
        config,
        out_path=out_path,
        count=args.count,
        seed=settings.seed,
        endpoint=settings.endpoint,
        model=settings.model,
        mock=args.mock,
        dry_run=args.dry_run,
        checkpoint_every=teacher.checkpoint_every,
        num_ctx=teacher.num_ctx,
        temperature=teacher.temperature,
        timeout=args.timeout if args.timeout is not None else teacher.timeout_sec,
        think_strip=teacher.think_strip if args.think_strip is None else args.think_strip,
        enable_thinking=(
            teacher.enable_thinking
            if args.enable_thinking is None
            else args.enable_thinking
        ),
    )
    if args.dry_run:
        print("[dry-run] no rows written")
    print(
        f"teacher: endpoint={settings.endpoint} model={settings.model} "
        f"seed={settings.seed} num_ctx={teacher.num_ctx} "
        f"temperature={teacher.temperature} checkpoint_every={teacher.checkpoint_every} "
        f"enable_thinking={teacher.enable_thinking} think_strip={teacher.think_strip} "
        f"out={out_path}"
    )
    print(summary.summary_text())
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
