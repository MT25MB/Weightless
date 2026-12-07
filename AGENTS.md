# AGENTS.md — Weightless

## Project Overview
`weightless` is a zero-cost, open-source pipeline and portable inference harness that distills responses from a local teacher LLM into compact, task-specific student models and benchmarks them across constrained hardware tiers.

## Core Principles
- **Narrow tasks first:** Optimize for focused, verifiable tasks (e.g., CLI commands, structured JSON) before general chat.
- **Zero-cost & local-first:** Default to local endpoints (Ollama / OpenAI-compatible local servers) and open-source tooling; never hardcode paid API keys.
- **Deterministic data quality:** Every generated training sample must pass schema, syntax, and safety/rule checks before entering training splits.
- **Small vertical slices:** Implement one script or module at a time with unit tests and clear CLI flags (`--help`, `--dry-run`, `--seed`).

## Conventions & Tooling
- **Language:** Python 3.11+ with type hints, `pydantic` or `dataclasses`, and `pytest`.
- **Configs:** Store hardware tiers and task definitions as YAML under `configs/`.
- **Data format:** JSONL (`*.jsonl`) with explicit metadata (`task_id`, `teacher_model`, `prompt`, `response`).
- **Testing:** Run `pytest` after every code change; keep tests fast and offline-capable (use fixtures/mocks instead of requiring a live GPU or running LLM server).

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
