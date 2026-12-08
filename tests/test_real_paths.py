"""Fast offline tests for the non-mock network, device, and export paths."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from types import SimpleNamespace

import pytest

from runtime import runner
from scripts import export_quant as eq
from scripts import generate_data as gd
from scripts import train_student as ts
from weightless.task_schema import load_task_config


def make_row(prompt: str, response: str) -> dict:
    return {
        "prompt": prompt,
        "response": response,
        "task_id": "cli_helper_v1",
        "teacher_model": "local-teacher",
    }


def test_http_429_respects_retry_after(monkeypatch):
    headers = {"Retry-After": "3"}

    def failing_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 429, "too many requests", headers, io.BytesIO()
        )

    monkeypatch.setattr(gd.urllib.request, "urlopen", failing_urlopen)
    with pytest.raises(gd.RateLimitError) as excinfo:
        gd.request_completion("http://localhost:11434/v1/chat/completions", {}, timeout=1)
    assert excinfo.value.retry_after == 3.0


def test_non_retryable_http_error_fails_fast(monkeypatch):
    def failing_urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "unauthorized", {}, io.BytesIO())

    monkeypatch.setattr(gd.urllib.request, "urlopen", failing_urlopen)
    with pytest.raises(gd.GenerationError) as excinfo:
        gd.request_completion("http://localhost:11434/v1/chat/completions", {}, timeout=1)
    assert not isinstance(excinfo.value, gd.RateLimitError)


def test_generate_response_uses_retry_after_delay():
    delays = []
    attempts = []

    def flaky(url, payload):
        attempts.append(url)
        if len(attempts) == 1:
            raise gd.RateLimitError("throttled", retry_after=1.5)
        return {"response": "df -h"}

    response = gd.generate_response(
        "prompt", mock=False, endpoint="http://localhost:11434", model="m", seed=1,
        request_fn=flaky, sleep_fn=delays.append,
    )
    assert response == "df -h"
    assert delays == [1.5]


def test_partial_failure_keeps_saved_rows_and_logs_progress(tmp_path):
    config = load_task_config()
    out = tmp_path / "raw.jsonl"
    logs = []

    def flaky(url, payload):
        text = payload.get("prompt") or payload.get("messages", [{}])[0].get("content", "")
        if "port 8080" in text:
            raise gd.GenerationError("server timeout")
        return {"response": "find . -maxdepth 1 -type f"}

    summary = gd.generate_dataset(
        config,
        out_path=out,
        count=60,
        seed=42,
        endpoint="http://localhost:11434/v1",
        model="teacher",
        request_fn=flaky,
        sleep_fn=lambda _: None,
        checkpoint_every=1,
        progress_fn=logs.append,
    )
    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert summary.failed >= 1  # at least the "port 8080" prompt fails
    # count caps at unique prompts: generation variants normalize to their base
    assert summary.generated + summary.failed == summary.requested
    assert summary.requested <= 60
    assert len(saved) == summary.generated
    assert any("tok/s" in message and "eta" in message for message in logs)
    checkpoint = json.loads((tmp_path / "raw.jsonl.checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["rows_written"] == summary.generated


@pytest.mark.parametrize(
    ("free_gib", "directml", "expected"),
    [
        (6.0, False, "cuda"),
        (0.5, False, "cpu"),
        (0.5, True, "directml"),
    ],
)
def test_device_detection(monkeypatch, free_gib, directml, expected):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (int(free_gib * 1024**3), 8 * 1024**3),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_directml = SimpleNamespace(is_available=lambda: directml)
    monkeypatch.setitem(sys.modules, "torch_directml", fake_directml)
    assert ts.detect_device() == expected


def test_device_detection_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert ts.detect_device() == "cpu"


def test_gguf_export_prepares_conversion_and_quantization(tmp_path, monkeypatch):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"adapter")
    llama_dir = tmp_path / "llama.cpp"
    llama_dir.mkdir()
    (llama_dir / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    (llama_dir / "llama-quantize.exe").write_bytes(b"tool")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(llama_dir))
    def fake_merge(checkpoint, base, merged):
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "model.safetensors").write_bytes(b"merged-weights")
        (merged / "config.json").write_text("{}", encoding="utf-8")
        return merged

    monkeypatch.setattr(eq, "merge_adapter", fake_merge)

    manifest = eq.export_artifact(
        adapter_dir,
        tmp_path / "artifacts",
        "q4_k_m",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        merge=True,
    )

    assert manifest["adapter_merged"] is True
    assert manifest["export_format"] == "gguf"
    assert manifest["preparation_commands"][0][1].endswith("convert_hf_to_gguf.py")
    assert manifest["quantization_command"][-1] == "Q4_K_M"
    assert any("llama-quantize" in part for part in manifest["quantization_command"])


def test_gguf_export_falls_back_to_safetensors_without_llama_cpp(tmp_path, monkeypatch):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(eq, "find_llama_cpp_tools", lambda _: (None, None))

    def fake_merge(checkpoint, base, merged):
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "model.safetensors").write_bytes(b"merged-weights")
        return merged

    monkeypatch.setattr(eq, "merge_adapter", fake_merge)
    manifest = eq.export_artifact(
        adapter_dir, tmp_path / "out", "gguf", base_model="base", merge=True
    )
    assert manifest["export_format"] == "safetensors_fallback"
    assert (tmp_path / "out" / "manifest.json").is_file()


def test_runner_gguf_inference_with_stub(monkeypatch, tmp_path):
    gguf = tmp_path / "student.gguf"
    gguf.write_bytes(b"gguf")

    class FakeLlama:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def create_completion(self, prompt, max_tokens, temperature):
            return {"choices": [{"text": "```\nfind . -name '*.log'\n```"}]}

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=FakeLlama))
    monkeypatch.setattr(runner, "resolve_device", lambda _: "cpu")
    assert runner.infer("find logs", gguf, 16, False) == "find . -name '*.log'"


def test_runner_hf_adapter_inference_with_stubs(monkeypatch, tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 2
        eos_token = "</s>"

        def __call__(self, text, return_tensors=None):
            return {"input_ids": [[1, 2, 3]]}

        def decode(self, tokens, skip_special_tokens=True):
            return "ps aux"

    class FakeModel:
        def eval(self):
            return self

        def to(self, device):
            return self

        def generate(self, **kwargs):
            return [[1, 2, 3, 4]]

    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(no_grad=lambda: FakeNoGrad()),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: FakeTokenizer()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda _: FakeModel()),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            PeftModel=SimpleNamespace(
                from_pretrained=lambda base, adapter: FakeModel()
            )
        ),
    )
    monkeypatch.setattr(runner, "resolve_device", lambda _: "cpu")
    assert runner.infer("show processes", adapter, 16, False, "base-model") == "ps aux"

def test_negative_retry_after_is_clamped(monkeypatch):
    headers = {"Retry-After": "-5"}

    def failing_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 429, "too many requests", headers, io.BytesIO()
        )

    monkeypatch.setattr(gd.urllib.request, "urlopen", failing_urlopen)
    with pytest.raises(gd.RateLimitError) as excinfo:
        gd.request_completion("http://localhost:11434/v1/chat/completions", {}, timeout=1)
    assert excinfo.value.retry_after == 0.0
