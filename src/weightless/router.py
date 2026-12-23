"""Task and quantization routing for local Weightless inference.

Model paths resolve from WEIGHTLESS_HOME (default D:\\Weightless\\v0.1.0).
Inference uses a local Ollama HTTP endpoint by default and can be replaced by
any callable for tests or embedding.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from weightless.guardrails import TASKS, GuardrailError, strip_reasoning, validate
from weightless.prompts import format_student_prompt
from weightless.task_schema import is_local_endpoint

QUANTS = ("Q8_0", "Q4_K_M")
QUANT_SUFFIX = {"Q8_0": "q8_0", "Q4_K_M": "q4_k_m"}
DEFAULT_HOME = r"D:\Weightless\v0.1.0"
DEFAULT_OLLAMA = "http://127.0.0.1:11434"
DEFAULT_SERVED_MODEL = "weightless-v6-q4"
# Local endpoints answer with small JSON; anything past this is a malfunction.
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def _read_capped(response) -> bytes:
    """Read a response body, refusing anything beyond MAX_RESPONSE_BYTES."""
    body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise OSError(f"response exceeds MAX_RESPONSE_BYTES ({MAX_RESPONSE_BYTES})")
    return body

# task, quant, prompt -> raw model text
Generator = Callable[[str, str, str], str]


@dataclass
class WeightlessRouter:
    """Resolve artifacts per task/quant and gate every generated answer."""

    home: Path = field(
        default_factory=lambda: Path(os.environ.get("WEIGHTLESS_HOME") or DEFAULT_HOME)
    )
    ollama: str = field(
        default_factory=lambda: os.environ.get("WEIGHTLESS_OLLAMA") or DEFAULT_OLLAMA
    )
    served_model: str = DEFAULT_SERVED_MODEL
    generator: Generator | None = None

    def model_path(self, task: str, quant: str) -> Path:
        """Local GGUF for a task/quant, preferring the multi-task artifact."""
        if task not in TASKS:
            raise ValueError(f"unknown task: {task}")
        if quant not in QUANTS:
            raise ValueError(f"unknown quant: {quant}")
        suffix = QUANT_SUFFIX[quant]
        root = self.home / "artifacts"
        preferred = root / "student-multi-v6" / suffix
        for directory in (preferred, root):
            if not directory.is_dir():
                continue
            candidates = sorted(
                path
                for path in directory.rglob("*.gguf")
                if suffix in path.name.casefold()
                and "f16" not in path.name.casefold()
            )
            if candidates:
                return candidates[-1]
        raise FileNotFoundError(f"no {quant} GGUF for {task} under {root}")

    def _http_generate(self, task: str, quant: str, prompt: str) -> str:
        if not is_local_endpoint(self.ollama):
            raise ValueError(
                "non-local Weightless endpoint violates the local-first policy: "
                f"{self.ollama!r}"
            )
        payload = {
            "model": self.served_model,
            "prompt": format_student_prompt(prompt),
            "raw": True,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 2048},
        }
        request = urllib.request.Request(
            self.ollama.rstrip("/") + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            raw = _read_capped(response)
        try:
            data = json.loads(raw.decode("utf-8-sig"))
        except (ValueError, RecursionError) as exc:
            raise OSError(f"unexpected response from {self.ollama}: {exc}") from exc
        if not isinstance(data, dict):
            raise OSError(
                f"unexpected response from {self.ollama}: expected a JSON object, "
                f"got {type(data).__name__}"
            )
        return str(data.get("response", ""))

    def generate(
        self,
        task: str,
        prompt: str,
        quant: str = "Q4_K_M",
        *,
        schema: dict[str, str] | None = None,
        positive: Iterable[str] = (),
        negative: Iterable[str] = (),
        max_chars: int | None = None,
        allow_extra_keys: bool = True,
        max_attempts: int = 2,
    ) -> str:
        """Generate, then clean and validate; retry until valid or exhausted."""
        if task not in TASKS:
            raise ValueError(f"unknown task: {task}")
        if quant not in QUANTS:
            raise ValueError(f"unknown quant: {quant}")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        generate = self.generator or self._http_generate
        last: GuardrailError | None = None
        for _ in range(max_attempts):
            answer = strip_reasoning(generate(task, quant, prompt))
            try:
                validate(
                    task,
                    answer,
                    schema=schema,
                    positive=positive,
                    negative=negative,
                    max_chars=max_chars,
                    allow_extra_keys=allow_extra_keys,
                )
                return answer
            except GuardrailError as exc:
                last = exc
        raise GuardrailError(f"no valid answer after {max_attempts} attempt(s): {last}")
