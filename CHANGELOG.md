# Changelog

All notable changes to Weightless are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and versions use semantic
versioning once releases are cut.

The repository ships the pipeline and tooling; trained weights are released
separately, if at all. Benchmark figures on the project site come from a small
experimental run and are labelled as such.

## [Unreleased]

## [0.3.0] - 2026-12-21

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
- Batch execution in the standalone runner (`--prompts-file`, `--task`,
  `--json`) with per-item verifier verdicts and errors.
- Shared storage policy (`weightless.storage`), applied to pipeline, training,
  export, filtering and profiling outputs so heavy files stay on `D:`.
- Site benchmark release runners and parity/tier/distill entry points that
  compose the verified implementations instead of duplicating them.
- A measured `q4_k_m` vs `q8_0` comparison (GGUF size, device VRAM, per-task p95
  latency and pass rate) documented in the README.
- `sql_query_v1` (read-only SQL) and `shell_pipeline_v1` (staged POSIX pipelines)
  deterministic verifiers, each with a runtime twin, golden rows and wiring
  across the evaluation, filtering and benchmarking tools.
- `scripts/compare_runs.py`: snapshot comparator that keeps pending cells
  pending instead of inventing numbers.
- `scripts/preflight_weightless.ps1` and `scripts/postrun_weightless.ps1`:
  PowerShell 5.1 helpers for storage, teacher, ledger and gate checks.
- `.github/workflows/offline-gates.yml`: offline CI for the three gates with a
  tracked-weight guard.
- `scripts/weightless_cli.py` and `scripts/weightless_profile.ps1`: dry-run
  student wrappers over the shared verifiers.
- A frozen held-out adversarial split per task (`tests/fixtures/heldout/`),
  excluded from training and filtering, hash-frozen with zero prompt overlap
  against the seeds and golden rows. On it both `q4_k_m` and `q8_0` handle 4 of
  6 `shell_pipeline_v1` cases: all hostile rows are rejected, the plain accepts
  fail.

### Changed

- The teacher endpoint defaults to native Ollama, where `num_ctx` is honored;
  thinking is disabled where supported and stripped where it leaks.
- Regex answers get a 160-token budget, and the teacher completion cap is 192.
- Multi-task train/val loading validates each row with its own task rules.
- The runtime guardrail unwraps tilde fences and attributed think tags, and the
  CLI enforces each task config's length cap, closed schema and regex cases.
- Evaluation strips think blocks and fences before scoring, and split reports
  carry per-task balance. Benchmark tier lists derive from
  `configs/targets.yaml` instead of duplicated tuples.
- A CLI `--endpoint` override can no longer bypass the loopback-only policy.
- Evaluation HTTP predictors are bounded to each task's one-line token
  budget with a newline stop, so a student answer can no longer run away into
  multi-minute, multi-line completions.

### Fixed

- Generation variant suffixes ("[variant 2]") are collapsed during prompt
  normalization, so a repeated prompt can no longer sit in both train and val.
- Malformed report, checkpoint and JSONL inputs are reported instead of
  crashing: non-object JSON replies, corrupt or truncated checkpoint files,
  deeply nested JSON in every report and dataset reader, and unreadable seed
  lines.
- Split normalization reports malformed JSONL and undecodable files as a clean
  CLI error instead of a traceback.
- A whitespace-only CLI answer is rejected as `empty_response` instead of
  raising, and an empty `WEIGHTLESS_HOME` / `WEIGHTLESS_OLLAMA` falls back to the
  `D:` / loopback defaults instead of the current directory and an empty URL.
- `weightless.perf.percentile` rejects quantiles outside 0..1 instead of
  returning a wrong number or raising an index error.
- Nested, repeated and unclosed `think` blocks are stripped with a name-aware
  tag stack, language tags glued onto inline fences are dropped, CRLF fences
  unwrap, and multi-line JSON answers are rejected consistently with the other
  runtime checkers.
- Adversarial scoring strips think blocks and fences like every other
  evaluation mode, and a profile row claiming `measured: true` must carry its
  core timing metrics.
- Report ingestion tolerates deeply nested JSON and undecodable export
  manifests, and the site verifier flags a `benchmarks.js` payload that
  disagrees with `benchmarks.json`.
- Export records the true artifact size across every exported file, and
  duplicate quantization variants are rejected.
- The Trainer's final train loss is recorded when no step losses are logged.
- Path assertions pass on Linux CI as well as Windows.
- `postrun_weightless.ps1` takes `-WeightlessHome` / `-OllamaModelsDir` like the
  preflight helper, so its offline smoke test passes on Linux runners without a
  `D:` drive, and its repo-relative paths resolve on both platforms.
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

## [0.1.0]

Release line summary. The annotated `v0.1.0` tag was cut at `9829f1e`; later
changes are listed under Unreleased above.

**Architecture**

- Local-first distillation: teacher generation (Ollama, `num_ctx: 2048`,
  checkpoint sidecars) -> deterministic filtering and deduplication -> 80/10/10
  splits -> LoRA SFT -> GGUF export (`q4_k_m`, `q8_0`) -> evaluation, parity and
  hardware-tier benchmarking -> static project site.
- Installable `weightless` package (router, guardrails, strict pydantic configs,
  CLI) plus a standalone `runtime/runner.py` harness for single and batch runs.

**Deterministic task verifiers**

- `cli_helper_v1`: single line, length cap, no backticks/fences, blocked
  substrings, allow-listed first token, no shell chaining.
- `json_formatter_v1`: single line, strict JSON object, required keys, declared
  types, closed schema, strict constants, no duplicate keys.
- `regex_builder_v1`: single line, `re.compile` validity, match/reject
  assertions, catastrophic-backtracking shapes blocked.
- Think blocks and fences are stripped before evaluation, and rejected when
  they leak into dataset rows.

**Storage isolation**

- Datasets, checkpoints, GGUFs and models live on `D:\Weightless\v0.1.0`
  (`D:\OllamaModels` for the teacher). Heavy files never enter Git, and the
  pipeline tools reject `C:` paths outside mock/dry-run modes.

**Measured vs pending ledger**

- Only non-mock runs on real hardware count as measured. Unmeasured rows are
  labelled `unmeasured:`/pending and carry no numbers; the site payload and
  release manifest are audited for honesty before publishing.

**Results (measured)**

- Tier0 verifier pass rate is 0.0 for both `q4_k_m` and `q8_0` on all three
  tasks; bounding completions to the task budget cut p95 to 154-1562 ms from
  994-90,500 ms.
- `q4_k_m` is 379 MB against 506 MB for `q8_0` and uses 439 MiB against 566 MiB
  of device VRAM.
- `tier1_constrained_cpu` and `tier2_extreme_edge` remain `pending/unmeasured`:
  neither has run on matching hardware.
- The `v0.1.0` tag is immutable at `9829f1e`; the next release is tagged with
  `git tag -a v0.1.1 -m "Weightless v0.1.1"` and `git push origin v0.1.1`
  (never bundling weights).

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
