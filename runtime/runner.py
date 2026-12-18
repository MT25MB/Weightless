#!/usr/bin/env python3
"""Single-prompt inference runner that prints only the clean command string.

Supports GGUF (llama-cpp-python), merged Transformers checkpoints, and PEFT
LoRA adapters on CUDA / DirectML / CPU.

Usage:
    python runtime/runner.py --mock --prompt "Find all .log files larger than 100MB"
    python runtime/runner.py --model-path artifacts/student-q4 \
        --prompt "check listening port 8080" --max-tokens 64
    python runtime/runner.py --model-path runs/student-lora \
        --base-model Qwen/Qwen2.5-0.5B-Instruct --prompt "list log files"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.generate_data import clean_response, deterministic_mock_response
from scripts.train_student import detect_device
from weightless.guardrails import TASKS, GuardrailError, strip_reasoning, validate
from weightless.prompts import format_student_prompt
from weightless.task_schema import task_limits

DEFAULT_MAX_TOKENS = 64
DEFAULT_CTX = 2048
DEFAULT_TIMEOUT = 120.0
# Local endpoints answer with small JSON; anything past this is a malfunction.
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def _read_capped(response) -> bytes:
    """Read a response body, refusing anything beyond MAX_RESPONSE_BYTES."""
    body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise OSError(f"response exceeds MAX_RESPONSE_BYTES ({MAX_RESPONSE_BYTES})")
    return body
BACKENDS = ("auto", "llama_cpp", "llama_cli", "llama_server", "transformers")
# Task-shaped offline answers; cli_helper stays prompt-driven (MOCK_RULES).
MOCK_TASK_ANSWERS = {
    "json_formatter": (
        '{"event": "mock", "user": "mock", "ip": "127.0.0.1", '
        '"timestamp": "1970-01-01T00:00:00Z"}'
    ),
    "regex_builder": r"^[a-z]+$",
}


def mock_answer(task: str | None, prompt: str) -> str:
    """Deterministic offline answer that respects the requested task's shape."""
    answer = MOCK_TASK_ANSWERS.get(task or "")
    return answer if answer is not None else deterministic_mock_response(prompt)
_MODEL_CACHE: dict = {}


class RunnerError(RuntimeError):
    """Raised when local inference cannot be performed."""


def clean_command(text: str) -> str:
    """Return one bare command line, without reasoning, prose, fences or blanks."""
    cleaned = clean_response(strip_reasoning(text))
    for line in cleaned.splitlines():
        if line.strip():
            return line.strip()
    return ""


def resolve_device(requested: str = "auto") -> str:
    return detect_device() if requested == "auto" else requested


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        # A stub module injected in tests may lack __spec__.
        return name in sys.modules


def find_llama_cli() -> str | None:
    for name in ("llama-cli", "llama-cli.exe"):
        executable = shutil.which(name)
        if executable:
            return executable
    return None


def resolve_backend(
    model_path: Path, requested: str = "auto", server_url: str | None = None
) -> str:
    """Pick a backend: explicit wins, otherwise probe what is available."""
    if requested != "auto":
        return requested
    if server_url:
        return "llama_server"
    if model_path.is_file():
        if module_available("llama_cpp"):
            return "llama_cpp"
        if find_llama_cli():
            return "llama_cli"
        return "llama_cpp"  # surfaces the install message
    return "transformers"


def _gguf_generate(model_path: Path, prompt: str, max_tokens: int, device: str) -> str:
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RunnerError(
            "GGUF inference needs: pip install llama-cpp-python "
            "(CPU wheels are sufficient; --mock stays offline)"
        ) from exc

    key = f"gguf:{model_path}:{device}"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = Llama(
            model_path=str(model_path),
            n_ctx=DEFAULT_CTX,
            n_gpu_layers=-1 if device == "cuda" else 0,
            verbose=False,
        )
    completion = _MODEL_CACHE[key].create_completion(
        format_student_prompt(prompt), max_tokens=max_tokens, temperature=0.0
    )
    try:
        return completion["choices"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RunnerError(f"unexpected llama.cpp completion: {completion!r}") from exc


def _llama_cli_generate(model_path: Path, prompt: str, max_tokens: int) -> str:
    executable = find_llama_cli()
    if executable is None:
        raise RunnerError(
            "llama-cli not found on PATH; install llama.cpp, use "
            "--backend llama_cpp, or pass --server-url (--mock stays offline)"
        )
    full_prompt = format_student_prompt(prompt)
    command = [
        executable,
        "-m", str(model_path),
        "-p", full_prompt,
        "-n", str(max_tokens),
        "--temp", "0",
        "-no-cnv",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=DEFAULT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RunnerError(f"llama-cli failed: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        raise RunnerError(
            f"llama-cli exited {completed.returncode}: "
            f"{detail[-1] if detail else 'no output'}"
        )
    output = completed.stdout
    if full_prompt in output:
        output = output.split(full_prompt, 1)[1]
    else:
        # llama-cli may trim the trailing space or wrap the echoed prompt;
        # drop those lines so only the answer remains.
        lines = output.splitlines()
        while lines and lines[0].strip() and lines[0].strip() in full_prompt:
            lines.pop(0)
        output = "\n".join(lines)
    return output


def _llama_server_generate(
    server_url: str | None, prompt: str, max_tokens: int
) -> str:
    if not server_url:
        raise RunnerError(
            "llama-server inference needs --server-url "
            "(for example http://127.0.0.1:8080)"
        )
    url = server_url.rstrip("/") + "/completion"
    payload = {
        "prompt": format_student_prompt(prompt),
        "n_predict": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=DEFAULT_TIMEOUT) as response:
            data = json.loads(_read_capped(response).decode("utf-8-sig"))
    except OSError as exc:
        raise RunnerError(f"llama-server request failed: {exc}") from exc
    except (json.JSONDecodeError, RecursionError) as exc:
        raise RunnerError(f"llama-server returned non-JSON: {exc}") from exc
    content = data.get("content") if isinstance(data, dict) else None
    if not isinstance(content, str):
        raise RunnerError(f"unexpected llama-server response: {data!r}")
    return content


def _transformers_generate(
    model_path: Path, prompt: str, max_tokens: int, device: str, base_model: str | None
) -> str:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RunnerError(
            "local inference needs: pip install torch transformers accelerate "
            "(add peft for LoRA adapters, torch-directml for AMD GPUs on Windows). "
            "Use --mock for a fully offline deterministic run"
        ) from exc

    key = f"hf:{model_path}:{base_model}:{device}"
    if key not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        base = AutoModelForCausalLM.from_pretrained(base_model or str(model_path))
        model: Any
        if (model_path / "adapter_config.json").is_file():
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RunnerError("LoRA adapter inference needs: pip install peft") from exc
            model = PeftModel.from_pretrained(base, str(model_path))
        else:
            model = base
        if device == "directml":
            import torch_directml

            model.to(torch_directml.device())
        elif device == "cuda":
            model.to("cuda")
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        _MODEL_CACHE[key] = (tokenizer, model)

    tokenizer, model = _MODEL_CACHE[key]
    inputs = tokenizer(format_student_prompt(prompt), return_tensors="pt")
    if device == "directml":
        import torch_directml

        inputs = {name: tensor.to(torch_directml.device()) for name, tensor in inputs.items()}
    elif device == "cuda":
        inputs = {name: tensor.to("cuda") for name, tensor in inputs.items()}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    first_input = inputs[next(iter(inputs))]
    prompt_len = (
        first_input.shape[-1] if hasattr(first_input, "shape") else len(first_input[-1])
    )
    return tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)


def local_generate(
    prompt: str,
    model_path: Path,
    max_tokens: int,
    base_model: str | None = None,
    device: str = "auto",
    *,
    backend: str = "auto",
    server_url: str | None = None,
) -> str:
    """Generate with the selected local backend; tools are imported lazily."""
    resolved_device = resolve_device(device)
    resolved_backend = resolve_backend(model_path, backend, server_url)
    if resolved_backend == "llama_server":
        return _llama_server_generate(server_url, prompt, max_tokens)
    if (
        model_path.is_file()
        and model_path.suffix.lower() != ".gguf"
    ):
        raise RunnerError(
            f"unsupported model file: {model_path.name} (expected .gguf); "
            "pass a Hugging Face checkpoint directory instead"
        )
    if resolved_backend == "llama_cli":
        return _llama_cli_generate(model_path, prompt, max_tokens)
    if resolved_backend == "llama_cpp":
        return _gguf_generate(model_path, prompt, max_tokens, resolved_device)
    return _transformers_generate(
        model_path, prompt, max_tokens, resolved_device, base_model
    )


def infer(
    prompt: str,
    model_path: Path | None,
    max_tokens: int,
    mock: bool,
    base_model: str | None = None,
    device: str = "auto",
    *,
    backend: str = "auto",
    server_url: str | None = None,
    task: str | None = None,
) -> str:
    if mock:
        raw = mock_answer(task, prompt)
    else:
        if model_path is None:
            raise RunnerError("--model-path is required unless --mock is set")
        if not model_path.exists():
            raise RunnerError(f"model path not found: {model_path}")
        raw = local_generate(
            prompt, model_path, max_tokens, base_model, device,
            backend=backend, server_url=server_url,
        )
    command = clean_command(raw)
    if not command:
        raise RunnerError("model returned an empty command")
    return command


def verifier_reason(task: str | None, command: str) -> str | None:
    """The task guardrail's rejection reason, or None when it passes."""
    if task is None:
        return None
    limits = task_limits(task)
    try:
        validate(
            task,
            command,
            schema=dict(limits.key_types) if limits and limits.key_types else None,
            positive=(
                [case.input for case in limits.test_cases if case.match]
                if limits
                else ()
            ),
            negative=(
                [case.input for case in limits.test_cases if not case.match]
                if limits
                else ()
            ),
            max_chars=limits.max_chars if limits else None,
            allow_extra_keys=limits.allow_extra_keys if limits else True,
        )
    except GuardrailError as exc:
        return str(exc)
    return None


def load_prompts(path: Path) -> list[str]:
    """One prompt per non-empty line; a JSON row may carry a prompt field."""
    prompts: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            row = None
        if isinstance(row, dict) and isinstance(row.get("prompt"), str):
            prompts.append(row["prompt"])
        else:
            prompts.append(line)
    return prompts


def run_batch(
    prompts: list[str],
    model_path: Path | None,
    max_tokens: int,
    mock: bool,
    base_model: str | None = None,
    device: str = "auto",
    *,
    backend: str = "auto",
    server_url: str | None = None,
    task: str | None = None,
) -> dict:
    """Run every prompt, keeping each failure visible; no invented metrics."""
    records: list[dict] = []
    for index, prompt in enumerate(prompts):
        record: dict = {"index": index, "prompt": prompt}
        try:
            command = infer(
                prompt,
                model_path,
                max_tokens,
                mock,
                base_model,
                device,
                backend=backend,
                server_url=server_url,
                task=task,
            )
        except RunnerError as exc:
            record.update({"command": None, "verifier": None, "error": str(exc)})
        else:
            record.update(
                {
                    "command": command,
                    "verifier": verifier_reason(task, command),
                    "error": None,
                }
            )
        records.append(record)
    failed = sum(
        1
        for record in records
        if record["error"] is not None or record["verifier"] is not None
    )
    return {
        "records": records,
        "total": len(records),
        "failed": failed,
        "ok": len(records) - failed,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one prompt and print the clean command.")
    parser.add_argument("--model-path", type=Path, help="GGUF file or HF checkpoint directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="plain-English request")
    source.add_argument(
        "--prompts-file",
        type=Path,
        help="batch input: one prompt per line, or JSONL rows with a prompt field",
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--base-model", help="base model when --model-path is a LoRA adapter")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "directml", "cpu"],
        default="auto",
        help="inference device (auto detects CUDA/DirectML/CPU)",
    )
    parser.add_argument(
        "--backend",
        choices=list(BACKENDS),
        default="auto",
        help="local inference backend (auto probes llama_cpp, llama-cli, then transformers)",
    )
    parser.add_argument(
        "--server-url",
        help="running llama-server URL for --backend llama_server",
    )
    parser.add_argument("--mock", action="store_true", help="offline deterministic predictor")
    parser.add_argument(
        "--task", choices=list(TASKS), help="validate each answer with this task's guardrail"
    )
    parser.add_argument(
        "--json", action="store_true", help="batch output: one JSON record per line"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if args.prompts_file is not None:
        if not args.prompts_file.is_file():
            parser.error(f"prompts file not found: {args.prompts_file}")
        prompts = load_prompts(args.prompts_file)
        if not prompts:
            parser.error(f"no prompts in {args.prompts_file}")
        summary = run_batch(
            prompts,
            args.model_path,
            args.max_tokens,
            args.mock,
            args.base_model,
            args.device,
            backend=args.backend,
            server_url=args.server_url,
            task=args.task,
        )
        for record in summary["records"]:
            if args.json:
                print(json.dumps(record))
            elif record["error"] is not None:
                print(f"#{record['index']} error: {record['error']}")
            else:
                print(f"#{record['index']} {record['command']}")
        print(
            f"batch: {summary['total']} prompt(s), {summary['ok']} ok, "
            f"{summary['failed']} failed",
            file=sys.stderr,
        )
        return 0 if summary["failed"] == 0 else 1
    try:
        command = infer(
            args.prompt,
            args.model_path,
            args.max_tokens,
            args.mock,
            args.base_model,
            args.device,
            backend=args.backend,
            server_url=args.server_url,
            task=args.task,
        )
    except RunnerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    reason = verifier_reason(args.task, command)
    if args.json:
        print(
            json.dumps(
                {
                    "prompt": args.prompt,
                    "command": command,
                    "verifier": reason,
                    "error": None,
                }
            )
        )
        return 0 if reason is None else 1
    print(command)
    if reason is not None:
        print(f"error: verifier rejected the answer: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
