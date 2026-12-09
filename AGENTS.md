# AGENTS.md — Weightless

## Project Overview
`weightless` is a zero-cost, open-source pipeline and portable inference harness that distills responses from a local teacher LLM into compact, task-specific student models and benchmarks them across constrained hardware tiers.

## Tech Stack & Commands
- **Stack:** Python 3.11+ (setuptools, src layout), `pydantic` v2 for config models, `PyYAML` for configs, `argparse` CLIs, `pytest` for tests. Optional local inference: `llama-cpp-python`, `transformers`, `torch`, `peft`, `torch-directml`.
- **Install:** `python -m pip install -e ".[dev]"`
- **Test:** `python -m pytest` (offline only: no GPU, no `D:` drive, no live Ollama required)
- **Quality gate:** `python scripts/check_quality.py` (doc/site links, YAML configs, tracked artifacts, then pytest; add `--skip-tests` to skip pytest)
- **Lint / types:** `python -m ruff check scripts tests`, `python -m mypy scripts`
- **CLI:** `weightless --task cli_helper --quant Q4_K_M --prompt "list log files" --mock`
- **Docs/site sync:** `python scripts/sync_site.py`, `python scripts/sync_bench_docs.py --check`
- **Pipeline / eval (needs local artifacts on `D:`):** `python scripts/run_pipeline.py --help`, `python scripts/eval_model.py --help`, `python scripts/bench_targets.py --help`
- **PowerShell 5.1:** never document `&&` or `||`; use separate commands. PowerShell strips inner double quotes from native arguments, so pass JSON via `--schema-file` instead of inline `--schema`.

## Architecture & Data Flow
1. **Configs:** YAML under `configs/` is loaded and validated by `src/weightless/task_schema.py` into strict pydantic models (`extra="forbid"`; endpoints must be loopback).
2. **Teacher generation:** `scripts/generate_data.py` posts to the local Ollama endpoint from `configs/teacher.yaml` (`num_ctx: 2048`, thinking disabled and think-stripped), checkpointing raw JSONL under the teacher storage dirs.
3. **Filtering:** `scripts/filter_data.py` runs every row through `RowValidator` (empty, think leak, multi-line, fences, length, then task checks: shell allow-list and no chaining, strict JSON plus schema, regex compile/backtracking/samples), normalizes prompts for dedupe and checks cross-split overlap.
4. **Splitting and training:** `scripts/train_student.py` consumes train/val JSONL, validates splits per task, trains LoRA adapters, and promotes checkpoints by validation performance.
5. **Export:** `scripts/export_quant.py` converts to GGUF and quantizes (`Q8_0`, `Q4_K_M`) into `D:\Weightless\v0.1.0\artifacts\...`.
6. **Evaluation and benchmarking:** `scripts/eval_model.py` (split, golden, adversarial scoring with bounded retries) and `scripts/bench_targets.py` (hardware tiers from `configs/targets.yaml`) write measured JSON reports under `artifacts/benchmarks/`.
7. **Serving:** `src/weightless/router.py` resolves a GGUF per task/quant from `WEIGHTLESS_HOME` (default `D:\Weightless\v0.1.0`), calls Ollama or an injected generator, strips reasoning, and retries until `src/weightless/guardrails.py` accepts the answer.
8. **Standalone runner:** `runtime/runner.py` runs one prompt through GGUF (llama-cpp-python), `llama-cli`, `llama-server`, or Transformers/PEFT, with a fully offline `--mock` path.
9. **Docs:** measured report figures feed `README.md`, `MODEL_CARD.md` and the static site in `docs/` through `sync_site.py` / `sync_bench_docs.py`.

## Directory Map
- `src/weightless/` — installable package: CLI entrypoint, router, guardrails, config models, prompt wrapper, perf helpers.
- `runtime/` — standalone single-prompt inference runner (not part of the package).
- `scripts/` — pipeline, dataset, eval, benchmark and verification CLIs.
- `configs/` — YAML for teacher, student registry, per-task definitions and hardware targets.
- `tests/` — offline pytest suite (mocks and fixtures only).
- `docs/` — static site deployed by `.github/workflows/pages.yml`.
- `artifacts/` — local reports and exports (gitignored); heavy weights stay on `D:`.
- `build/` — setuptools output (gitignored).

## Strict Coding Patterns
- Match surrounding style: `from __future__ import annotations`, full type hints, dataclasses or pydantic models, and argparse CLIs exposing `--help`, `--dry-run`, `--seed` and `--mock` where inference is involved.
- Every script follows the same shape: `REPO_ROOT`/`SRC_DIR` bootstrap into `sys.path`, `build_parser()`, `main(argv: list[str] | None = None) -> int`, and `raise SystemExit(main())`.
- Tests must stay fast, deterministic and offline: `tmp_path` for files, `monkeypatch` for network/process boundaries, never a live GPU, Ollama server or `D:` drive.
- Heavy outputs belong on `D:\Weightless\v0.1.0` (or `D:\OllamaModels`); never write weights, datasets or large reports to `C:` or stage them in Git.
- Reports record whether they are mock or measured; mock numbers are never presented as measurements.

## Workflow Loop
1. Read relevant configs and existing files before editing.
2. Implement the minimal working change for the requested slice.
3. Add or update `pytest` tests covering edge cases and failure modes.
4. Run `pytest` and summarize what changed, what passed, and any remaining limitations.

## Keeping results and docs in sync
- When evaluation or benchmark output changes, update all three surfaces together: `README.md`, `MODEL_CARD.md`, and the site in `docs/index.html` (benchmark tables, chart captions and pending rows).
- Only non-mock runs on real hardware count as measured results. Mock-mode figures are placeholders and are never presented as measurements.
- Keep unavailable numbers explicitly pending rather than estimating them.
- The site lives in `docs/` and deploys through `.github/workflows/pages.yml`; asset URLs are version-stamped at deploy time, so no manual cache busting is needed.

## Anti-overfitting and dataset hygiene
Every training or dataset run must:
- Deduplicate records across sources and splits before splitting into train, validation and held-out evaluation sets, and keep the held-out set isolated from training and validation tuning.
- Track validation loss and task accuracy alongside training loss. Promote checkpoints by validation performance, never by training loss alone.
- Check for large train-vs-eval gaps or template memorization; when one appears, add data, tighten filtering or train fewer epochs.
- Keep caches, datasets, checkpoints and `.gguf` artifacts on `D:\Weightless\v0.1.0`. `C:` stays untouched and large weights or datasets never enter Git.

- Before committing, run `python -m pytest` and `python scripts/check_quality.py`. After committing, push to `main`.

## Fragile Areas / Gotchas
- `scripts/eval_model.py` and `scripts/bench_targets.py` are large and their report schemas are consumed by `sync_site.py`, `sync_bench_docs.py`, `check_perf_budget.py` and the docs/site. Changing a report field ripples outward.
- `scripts/filter_data.py` gatekeepers are shared by generation, evaluation, adversarial fixtures and fuzzing. A loosened rule silently changes every dataset.
- The student prompt wrapper in `src/weightless/prompts.py` must match training exactly; a different shape at serve time degrades answers silently.
- `WeightlessRouter.model_path` depends on the `D:` artifact layout (`student-multi-v6/<quant>/...`); missing files surface as `FileNotFoundError` only at runtime.
- Config models are strict (`extra="forbid"`): a new YAML key needs a matching pydantic field or loading fails.
- PowerShell 5.1 quoting: use `--schema-file` rather than inline JSON; no `&&`/`||`.
- `v0.1.0` is an annotated tag fixed at `9829f1e`; do not re-point it without an explicit decision.
- `tests/test_real_paths.py` and `tests/test_storage_isolation.py` encode the `D:`/`C:` storage policy; keep them passing when touching path handling.
