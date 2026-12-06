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
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.generate_data import clean_response, deterministic_mock_response
from scripts.train_student import detect_device

DEFAULT_MAX_TOKENS = 64
DEFAULT_CTX = 2048
_MODEL_CACHE: dict = {}


class RunnerError(RuntimeError):
    """Raised when local inference cannot be performed."""


def clean_command(text: str) -> str:
    """Return one bare command line, without prose, fences, backticks or blanks."""
    cleaned = clean_response(text)
    for line in cleaned.splitlines():
        if line.strip():
            return line.strip()
    return ""


def resolve_device(requested: str = "auto") -> str:
    return detect_device() if requested == "auto" else requested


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
        f"Request: {prompt}\nCommand: ", max_tokens=max_tokens, temperature=0.0
    )
    return completion["choices"][0]["text"]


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
    inputs = tokenizer(f"Request: {prompt}\nCommand: ", return_tensors="pt")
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
) -> str:
    """Generate with a local GGUF or Transformers model; imports libs lazily."""
    resolved = resolve_device(device)
    if model_path.is_file():
        if model_path.suffix.lower() != ".gguf":
            raise RunnerError(
                f"unsupported model file: {model_path.name} (expected .gguf); "
                "pass a Hugging Face checkpoint directory instead"
            )
        return _gguf_generate(model_path, prompt, max_tokens, resolved)
    return _transformers_generate(model_path, prompt, max_tokens, resolved, base_model)


def infer(
    prompt: str,
    model_path: Path | None,
    max_tokens: int,
    mock: bool,
    base_model: str | None = None,
    device: str = "auto",
) -> str:
    if mock:
        raw = deterministic_mock_response(prompt)
    else:
        if model_path is None:
            raise RunnerError("--model-path is required unless --mock is set")
        if not model_path.exists():
            raise RunnerError(f"model path not found: {model_path}")
        raw = local_generate(prompt, model_path, max_tokens, base_model, device)
    command = clean_command(raw)
    if not command:
        raise RunnerError("model returned an empty command")
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one prompt and print the clean command.")
    parser.add_argument("--model-path", type=Path, help="GGUF file or HF checkpoint directory")
    parser.add_argument("--prompt", required=True, help="plain-English request")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--base-model", help="base model when --model-path is a LoRA adapter")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "directml", "cpu"],
        default="auto",
        help="inference device (auto detects CUDA/DirectML/CPU)",
    )
    parser.add_argument("--mock", action="store_true", help="offline deterministic predictor")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    try:
        print(
            infer(
                args.prompt,
                args.model_path,
                args.max_tokens,
                args.mock,
                args.base_model,
                args.device,
            )
        )
    except RunnerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
