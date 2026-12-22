# Technical write-up: Weightless v0.1.0 to v0.2.0

Weightless is a zero-cost, local-first distillation pipeline and portable inference
harness. A sub-1B student is distilled from a local teacher and gated by
deterministic verifiers before any row reaches a training split or a published
ledger. This note records what the v0.1.0-to-v0.2.0 work established, using only
figures that were actually measured.

## (a) Problem and deterministic verifier contracts

Small students emit noisy, conversational text. Instead of trusting the model,
every answer is checked by a deterministic verifier whose rules live in a YAML
contract under `configs/tasks/`:

| Task | Contract |
| --- | --- |
| `cli_helper_v1` | one line, 240 chars, no backticks/fences, blocked substrings, allow-listed first token |
| `json_formatter_v1` | one line, 400 chars, JSON object, required keys, declared types, no extra keys |
| `regex_builder_v1` | one line, 240 chars, `re.compile` valid, example cases match/reject |
| `sql_query_v1` | one line, 400 chars, read-only statement, balanced quotes/parens, blocked write keywords |
| `shell_pipeline_v1` | one line, 240 chars, at least two stages, allow-listed command per stage, no redirection |

The verifiers are shape and safety checks, not proofs of correctness.

## (b) Pre-check sanitization findings

`strip_reasoning` (`src/weightless/guardrails.py`) runs before every scoring
site in `scripts/eval_model.py` and `scripts/bench_targets.py`; `filter_data.py`
acts as the gatekeeper that rejects any residue rather than repairing it.

The audit found and fixed these stripping defects:

- A fence with a language tag leaked the tag for inline fences
  (`json{...}` instead of `{...}`); known tags are now dropped.
- CRLF line endings bypassed the whole-text fence match and leaked the tag and
  the carriage return; endings are normalized first.
- Nested think blocks leaked their tail because one open matched the first
  close; a name-aware tag stack now handles nested, repeated and unclosed tags.
- Multi-line JSON was accepted by the runtime JSON checker while the shell and
  regex checkers rejected newlines; all three now reject `\n` and `\r`.
- The adversarial scoring entry point skipped stripping entirely; it now uses
  `prepare_prediction` like every other mode.

Each fix is locked by regression tests (fence matrices per task, exact length
boundaries, malformed tag variants).

## (c) q4_k_m versus q8_0 trade-offs

Both variants are measured on the local rig. Latency figures are p95 from the
non-mock comparison reports of 2026-12-19; memory figures come from the recorded
VRAM footprint report and the GGUF sizes on `D:`.

| Signal | q4_k_m | q8_0 |
| --- | ---: | ---: |
| GGUF size | 379 MB | 506 MB |
| Device VRAM (Vulkan) | 439 MiB | 566 MiB |
| Server RSS | 206 MB | 206 MB |
| p95 `cli_helper_v1` | 1549 ms | 1562 ms |
| p95 `json_formatter_v1` | 326 ms | 365 ms |
| p95 `regex_builder_v1` | 154 ms | 211 ms |
| p95 `shell_pipeline_v1` | 3339 ms | 5115 ms |
| Verifier pass rate (all tasks) | 0.0 | 0.0 |

`q4_k_m` is the smaller artifact and is faster at p95 on every task. Because the
pass rate is 0.0 for both, quantization choice is not what limits quality: the
dominant remaining failure is answer style (prose instead of one task-shaped
line), which needs another distillation round.

Tier status, preserved as published:

| Tier | Status |
| --- | --- |
| `tier0_local_rig` | measured: p95 151.7 ms, 162.8 tok/s |
| `tier0_ryzen5900x_32gb_8gbvram` | measured: p95 1030.1 ms, 62.8 tok/s |
| `tier1_constrained_cpu` | pending/unmeasured |
| `tier2_extreme_edge` | pending/unmeasured |

v0.2.0 deltas: the line adds `sql_query_v1` and `shell_pipeline_v1`.
`shell_pipeline_v1` has the measured tier0 figures above; `tier2_extreme_edge`
has none and stays pending until constrained hardware runs it.

Held-out generalization (`shell_pipeline_v1`): on the frozen adversarial split,
which is excluded from training and filtering, both variants handle 4 of 6
cases - all four hostile rows are rejected and the two plain-accept rows fail,
matching the in-distribution result (verifier pass 0.0). The failure is on the
accept side, not on safety.

Both lower tiers are deferred for concrete reasons: `tier1_constrained_cpu`
needs a CPU-only host or VM capped at 2 GB RAM (this workstation has 32 GB and a
GPU, with no container runtime to enforce a cap), and `tier2_extreme_edge`
additionally needs a <= 50M-parameter tflite/int8 model and a 512 MB device.
The README runbooks list the exact steps for both.

## (d) D:-isolated zero-cost offline workflow

- Heavy assets live only on `D:\Weightless\v0.1.0` (datasets, checkpoints,
  adapters, GGUFs) and `D:\OllamaModels` (Ollama blobs and manifests). The repo
  checkout holds no weight files.
- `weightless.storage.drive_problems` rejects `C:` on every absolute heavy path;
  mock and dry-run modes label the allowance instead.
- `.gitignore` and `scripts/build_release_manifest.py` exclude `.gguf`,
  `.safetensors`, `.bin`, `.pt`, archives and large run/cache directories.
- The teacher is `qwen3.8:27b` at `num_ctx: 2048` on a loopback endpoint, with no
  credentials and no paid APIs.
- `scripts/preflight_weightless.ps1` checks the stores, the teacher config, the
  pending ledger rows and the gates before a track starts;
  `scripts/postrun_weightless.ps1` re-syncs, re-hashes the manifest and re-runs
  the gates afterwards.

## (e) Repro commands and next steps

All commands are Windows PowerShell 5.1 compatible:

```powershell
# prove the verifier strips before checking
python -m pytest -q tests\test_verifier_sanitization.py

# repeat the q4/q8 comparison on the recorded reports
python -m pytest -q tests\test_bench_targets.py tests\test_profile_quants.py

# dry-run the release workflow helpers (they print the exact command)
python scripts\weightless_cli.py sync-check
python scripts\weightless_cli.py compare-fixtures

# gates
python -m pytest
python scripts\sync_site.py --check
python scripts\check_quality.py
```

Next steps, in order of expected value:

1. Another distillation round with short, answer-only completions to fix the
   prose-first failure mode, then re-measure pass rates.
2. Measure `tier1_constrained_cpu` on CPU-only hardware with a 2 GB RAM ceiling.
3. `tier2_extreme_edge` stays pending until a <= 50M-parameter model and a
   tflite export exist.

## (f) v0.3.0 workflow: failure buckets, delta thresholds and fixture gates

This describes the workflow prepared for the next release; it does not claim a
published tag.

- **Failure buckets.** Every evaluation records exact, mutually exclusive
  counts under `failure_buckets`: `wrapper_leak` (think blocks, fences or
  backticks surviving sanitization), `schema_syntax_error` (malformed output
  after wrapper stripping), `policy_violation` (disallowed tokens, destructive
  patterns or constraint breaches) and `semantic_miss` (valid and compliant
  output that fails task semantics). Each failure increments exactly one
  bucket, so the counts sum to the failed rows; a pending row carries no
  bucket values at all.
- **Comparator.** `scripts/compare_runs.py` diffs two snapshots per
  `(tier|name, task, quant)`: pass rate, p50/p95 latency, tok/s, peak RSS and
  all four buckets with signed `after - before` deltas, plus a net
  improvements/regressions summary. `--fail-on-regression` exits non-zero on
  any measured regression (pass-rate drop, latency or memory increase, grown
  bucket, or `measured -> pending/unmeasured`), and `--max-<bucket>-delta`
  sets per-bucket tolerances (for example zero tolerance for `wrapper_leak`
  and `policy_violation`).
- **Pending rows are never coerced.** Transitions are explicit:
  `pending/unmeasured -> measured` (`newly_measured`),
  `measured -> pending/unmeasured` (`regression_missing`) and
  `unchanged_pending`. The unrun `tier1_constrained_cpu` and
  `tier2_extreme_edge` rows keep null metrics - no zeros, no estimates.
- **Fixture gates.** `tests/fixtures/compare/` holds a passing pair and a
  regressed snapshot; `.github/workflows/offline-gates.yml` runs the
  comparator against both with zero-tolerance thresholds and asserts that the
  passing pair exits `0` while the regressed pair exits non-zero.
- **Weight tracking stays at zero.** `.gitignore`, the release manifest and
  the workflow all refuse `\.(gguf|safetensors|bin|pt)$` paths.
- **Opt-in terminal helpers.** `scripts/weightless_profile.ps1` defines
  `Invoke-WeightlessDryRun` and the `wl-dry` alias; it is never auto-loaded
  and never edits `$PROFILE`. It checks that `$env:OLLAMA_MODELS` points at
  `D:\OllamaModels` and `$env:WEIGHTLESS_HOME` at `D:\Weightless\v0.1.0`,
  warning on a mismatch and writing nothing to `C:`.

PowerShell 5.1-safe usage (separate lines, no `&&`):

```powershell
. .\scripts\weightless_profile.ps1
wl-dry compare-fixtures
wl-dry -Command compare-fixtures -Execute
python scripts\weightless_cli.py compare-fixtures --execute
```
