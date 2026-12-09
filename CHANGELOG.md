# Changelog

All notable changes to Weightless are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and versions use semantic
versioning once releases are cut.

The repository ships the pipeline and tooling; trained weights are released
separately, if at all. Benchmark figures on the project site come from a small
experimental run and are labelled as such.

## [Unreleased]

### Added

- Multi-source seed ingestion (`scripts/seed_loader.py`): local JSONL/JSON/CSV,
  optional Parquet and Hugging Face datasets, dataset adapters, provenance
  (`task`, `source`, `license`), cross-source deduplication, task balancing and
  a deterministic held-out evaluation split.
- External seeds in generation (`--seed-file`, `--no-default-seeds`), with
  provenance copied onto accepted rows.
- Task validators for shell, JSON and regex answers, shared by generation,
  filtering, training and evaluation.
- LoRA fine-tuning with prompt-masked labels, validation-driven checkpoint
  selection, and a recorded train-vs-eval generalization gap.
- GGUF export and quantization (`Q8_0`, `Q4_K_M`, IQ profiles, int8, ONNX) with
  per-variant manifests and a safetensors fallback when llama.cpp is absent.
- Evaluation with verifier pass rate, exact and structural match, side-by-side
  candidate comparison, quantization parity, multi-task suites and golden
  regression rows.
- Hardware-tier benchmarking with cold/warm latency, tokens/sec, peak RSS,
  artifact sizes and explicit pass/fail gates per tier.
- Static project site with measured/unmeasured labelling, and
  `scripts/sync_site.py` to ingest benchmark and evaluation reports.
- Release manifest builder and a PowerShell Ollama helper.

### Changed

- The teacher endpoint defaults to native Ollama, where `num_ctx` is honored;
  thinking is disabled where supported and stripped where it leaks.
- Regex answers get a 160-token budget, and the teacher completion cap is 192.
- Multi-task train/val loading validates each row with its own task rules.

### Fixed

- Generation variant suffixes ("[variant 2]") are collapsed during prompt
  normalization, so a repeated prompt can no longer sit in both train and val.
- Mock benchmark and evaluation reports are never marked as measured on the
  site; they produce a labelled `mock` status instead.
- The tokens/sec drop gate counts baseline tokens from baseline outputs.
- Timestamped report filenames no longer collide within one second.
- A rejected row no longer reserves its response in output deduplication.
- Echoed prompts from `llama-cli` are no longer returned as commands.
- Unclosed reasoning blocks are stripped, and empty answers report an explicit
  `empty_response` reason.
- Directory report ingestion breaks timestamp ties deterministically.
- Every GGUF quantization label (`q8_0`, `iq4_xs`, `iq2_m`, ...) is recognized
  in candidate metadata.

### Notes

- No trained weights are included in this repository.
- The `v0.1.0` tag marks the first tagged release; later changes are listed
  above under Unreleased.

## [0.2.0] - Planned

- Serve the student with the same raw completion format it was trained on,
  then re-measure held-out accuracy (the chat-template mismatch is the
  dominant failure slice).
- Expand held-out edge-case slices per task: quoted CLI paths and flag order,
  nested JSON and wrong value types, anchored and backtracking regexes.
- Benchmark additional hardware and runtime tiers; only one workstation has
  been measured so far.
- Train on the complete multi-source split once the scaled teacher run lands,
  and sync a real evaluation report for all three tasks.
- Strengthen verifiers beyond shape checks: semantic JSON value checks and
  regex sanity beyond the example cases.
