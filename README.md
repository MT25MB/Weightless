<img src="docs/assets/Weightless_Logo.png" alt="Weightless" width="150" style="display: block; margin-bottom: 1rem;" />

# Weightless

Weightless is a compact, open-source language model distilled from a stronger local teacher and built to run on constrained hardware. It does not try to be a general-purpose assistant. It handles narrow, checkable tasks, such as one-line CLI commands, strict JSON and small regexes, where a sub-1B model can stay fast and predictable.

Five tasks ship in the catalog: `cli_helper_v1` turns a plain-English request into one POSIX/Linux command, `json_formatter_v1` turns a log line or key-value note into one strict JSON object, `regex_builder_v1` turns a pattern request into one Python regular expression, `sql_query_v1` turns a question into one read-only SQL statement, and `shell_pipeline_v1` turns a request into one staged POSIX pipeline. The generation, filter and build examples in this README cover the 3-task subset (`cli_helper_v1`, `json_formatter_v1`, `regex_builder_v1`); `docs/data/benchmarks.json` measures four tasks (`regex_builder_v1`, `cli_helper_v1`, `json_formatter_v1`, `shell_pipeline_v1`) and leaves `sql_query_v1` and `identity` unmeasured. `identity` is a sixth task config held at X=0/8 on the identity probe and is outside the measured catalog. Every generated row has to survive a deterministic verifier before it can join a training split, and each task brings its own rules.

[Project site](docs/index.html) · [Model card](MODEL_CARD.md) · [Technical write-up](docs/technical_writeup.md) · [Repository](https://github.com/MT25MB/Weightless) · [GGUF on Hugging Face](https://huggingface.co/MT-25/Weightless)

## What it does

The repository ships the pipeline that builds and checks Weightless. It generates synthetic training examples from a local teacher endpoint (such as Qwen3.8-27B via Ollama), filters bad or unsafe outputs with deterministic checks, fine-tunes Weightless, exports quantized artifacts, and measures memory, speed and accuracy across hardware tiers.

The pipeline talks to a teacher model running locally. It asks for shell commands, JSON objects or regex patterns, throws away the answers that break the task rules, splits what is left into train, validation and test sets, and fine-tunes Weightless with LoRA. It then scores Weightless against a baseline on held-out prompts and measures the exported artifact against the memory and latency envelopes of several hardware tiers.

Nothing here calls a paid API. Generation talks to Ollama or any OpenAI-compatible server on localhost. Everything else runs offline, including the test suite, and mock mode is how most of the suite runs.

## The Weightless Manifesto

We are in the "Netflix without ads" / "cheap Uber" era of AI. Frontier chat feels effortless and free today because venture capital subsidizes compute-heavy, unprofitable LLMs to build habit and dependency. Once those models become necessary and deeply wired into daily workflows, the bill arrives: ads, metered paywalls, rate limits, silent model deprecation, and inescapable corporate gatekeeping.

Durable access does not come from renting a frontier model by the token. It comes from good, lightweight, local open-source models that run on consumer hardware, with evaluation, quantization, and safety gates you can audit yourself. That is why Weightless exists: distill narrow, checkable tasks into sub-1B students, keep every filter and gate deterministic and offline, and ship artifacts you can run without a network or a subscription. The pipeline, the configs, and the tests are the product; the weights are yours to build.

Current release state (v0.22.0, untagged HOLD): v0.22.0 remains untagged pending carryover closure from v0.20.0/v0.21.0 (exit criteria 2 SATISFIED / 4 BLOCKED — identity probe X=0/8, JSON-only probe Y=0/3, candidate GGUF export, and diff_eval_runs.py are not met). Baseline anchor remains v0.19.0 (tag `c8767ce87f1e5376e8408af76ecaefd7b69a2da3`, peels to `a9c27b15f8aec3b8e245f20d46b7384ea52a1bcf`). See `docs/releases/v0.22.0-hold.md`; `docs/releases/v0.22.0-exit-review.md` is not yet committed, so this banner is grounded on the hold record rather than an exit review. Baseline artifacts, `docs/ollama/Modelfile`, `sha256-manifest.json`, and `quarantine.jsonl` remain immutable.

## How the pipeline works

```
teacher (localhost)
   |
   v
raw.jsonl --> filter --> clean.jsonl + rejected.jsonl
   |
   v
80/10/10 split --> train.jsonl / val.jsonl / test.jsonl
   |
   v
LoRA SFT (Weightless) --> checkpoints/student
   |
   v
evaluate (baseline vs student) --> reports/eval.{json,md}
   |
   v
export + quantize --> artifacts/student-q4
   |
   v
benchmark against tiers --> reports/benchmark.{json,md}
```

`scripts/run_pipeline.py` chains all seven stages into one command and writes every artifact into a single work directory.

The scripts read declarative YAML:

| Config | What it holds |
| --- | --- |
| `configs/teacher.yaml` | Teacher endpoint, model, context size, sampling, checkpoint cadence, storage paths |
| `configs/student.yaml` | Registry of compact student models (360M to 800M) and the default |
| `configs/targets.yaml` | Hardware tiers, memory envelopes and benchmark thresholds |
| `configs/tasks/cli_helper.yaml` | Shell-command task: prompt template, 50+ seed prompts, variation templates, command validation |
| `configs/tasks/json_formatter.yaml` | JSON task: required keys, value types, a closed schema |
| `configs/tasks/regex_builder.yaml` | Regex task: example cases the pattern must match or reject |

Each task declares a `task_type` (`shell`, `json` or `regex`), and the filter picks the matching checker: command shape and an allow-listed first token for shell tasks, parse and schema checks for JSON tasks, and `re.compile` plus example assertions for regex tasks. `cli_helper.yaml` predates the field and defaults to `shell`, so it needs no changes. The student registry works the same way: `train_student.py --student-model NAME` picks an entry, and `--base-model` still overrides it with any id or path.

## Quickstart

Python 3.11 or newer is required.

```powershell
python -m pip install -e ".[dev]"
```

The offline demo needs nothing else. Every stage runs with deterministic stubs:

```powershell
python scripts/run_pipeline.py --work-dir runs/demo --count 500 --mock
```

For a shorter check, `--smoke` implies mock mode, refuses a non-empty work dir, and writes a labelled `reports/site_summary.json` for the site:

```powershell
python scripts/run_pipeline.py --work-dir runs/smoke --smoke
```

To use your own teacher, start Ollama and pull a model first:

```powershell
ollama serve
ollama pull qwen3.8:27b
python scripts/run_pipeline.py --work-dir D:\weightless\runs\full --count 500
```

`configs/teacher.yaml` defaults to `qwen3.8:27b` at `http://localhost:11434` (native Ollama, so `num_ctx` is honored), with `num_ctx: 2048`, `temperature: 0.7`, a checkpoint sidecar every 25 rows, think-block stripping, and storage directories you can point at a fast SSD. Flags (`--endpoint`, `--model`, `--seed`, `--num-ctx`, `--max-attempts`, `--out`, `--teacher-config`) override it. Add `--dry-run` to print the resolved settings without writing anything. Without `--out`, rows go to `<datasets_dir>/raw/<task_id>.jsonl` with the checkpoint beside them.

On PowerShell (Windows or `pwsh` on Linux/WSL), `scripts/run_ollama.ps1` wraps the local teacher checks and each workflow stage:

```powershell
./scripts/run_ollama.ps1 -Action check      # is Ollama up with qwen3.8:27b?
./scripts/run_ollama.ps1 -Action serve      # start Ollama and pull the model if needed
./scripts/run_ollama.ps1 -Action generate -Count 50 -Out data/raw/cli_helper.jsonl
./scripts/run_ollama.ps1 -Action generate -Mock -Out data/raw/mock.jsonl
./scripts/run_ollama.ps1 -Action pipeline -Mock -WorkDir runs/smoke -ReportDir artifacts/benchmarks
```

The same helper exposes `filter`, `train`, `export`, `eval` and `bench`; `-Mock` maps to each script's offline path (`--mock`, or `--dry-run` for train and export).

If Windows blocks the script, run it as `powershell -ExecutionPolicy Bypass -File scripts/run_ollama.ps1 -Action check`.

One prompt through the runner:

```powershell
python runtime/runner.py --mock --prompt "Find all .log files larger than 100MB"
python runtime/runner.py --model-path runs/student-lora `
  --base-model Qwen/Qwen2.5-0.5B-Instruct --prompt "check port 8080"
```

The JSON and regex tasks run through the same commands with their own configs:

```powershell
python scripts/filter_data.py --in data/json_raw.jsonl --out data/json_clean.jsonl `
  --rejected data/json_rejected.jsonl --task-config configs/tasks/json_formatter.yaml
python scripts/filter_data.py --in data/regex_raw.jsonl --out data/regex_clean.jsonl `
  --rejected data/regex_rejected.jsonl --task-config configs/tasks/regex_builder.yaml
```

Add `--triage` for grouped failure categories and `--summary-out reports/filter.json` for a machine-readable keep/reject summary.

To filter all three tasks into clean train/val splits in one pass:

```powershell
python scripts/build_dataset.py --raw-dir data/raw --out-dir data/dataset
```

It expects `data/raw/<task>.jsonl` for each task and writes per-task clean and rejected files, plus `train.jsonl`, `val.jsonl` and `dataset_summary.json`.

Generation can run all three task configs in one seeded batch, with a separate resumable checkpoint per task:

```powershell
python scripts/generate_data.py --all-tasks --out data/raw --count 200
```

## Python SDK and CLI

The package exposes the guarded router and a `weightless` command (`python -m weightless` works without installing the script). `--mock` is fully offline; live runs use a local Ollama endpoint.

```powershell
python -m weightless --task cli_helper --quant Q4_K_M --prompt "list log files" --mock
# PowerShell 5.1 strips inner double quotes from native arguments, so pass the
# schema as a file there (--schema works in shells that preserve quoting):
'{"event": "str", "ip": "str"}' | Set-Content schema.json
python -m weightless --task json_formatter --quant Q8_0 --prompt "event=login user=a ip=10.0.0.5" `
  --schema-file schema.json --mock
```

```python
from weightless.router import WeightlessRouter

router = WeightlessRouter()   # WEIGHTLESS_HOME defaults to D:\Weightless\v0.1.0
answer = router.generate("cli_helper", "list log files", "Q4_K_M")
```

Every answer is stripped of think blocks and fences, then checked: one allow-listed CLI command with no shell chaining, strict JSON (optionally against a key/type schema), or a regex that compiles and matches the given samples. Invalid answers are retried up to `max_attempts`, then `GuardrailError` is raised.

`scripts/weightless_cli.py` is the dry-run-first subcommand wrapper for the release workflow (`preflight`, `eval-paired`, `compare`, `compare-fixtures`, `sync-check`, `manifest`): it prints the resolved stores (`D:\Weightless\v0.1.0`, `D:\OllamaModels`), the teacher scope (`qwen3.8:27b`, `num_ctx: 2048`) and the exact command, and runs nothing unless `--execute` is passed:

```powershell
python scripts\weightless_cli.py sync-check
python scripts\weightless_cli.py eval-paired
python scripts\weightless_cli.py compare-fixtures
python scripts\weightless_cli.py compare-fixtures --execute
python scripts\weightless_cli.py compare --base docs\data\benchmarks.json --candidate docs\data\benchmarks.json
```

`compare-fixtures` runs `scripts/compare_runs.py` over the checked-in snapshot pair under `tests/fixtures/compare/`: the dry run prints both invocations, and `--execute` requires exit `0` for the passing pair and a non-zero exit for the regressed pair - a threshold that stops firing is itself a failure.

For daily terminal use there is an opt-in profile snippet, `scripts\weightless_profile.ps1` - it is never auto-loaded and never edits your `$PROFILE`; dot-source it yourself:

```powershell
. .\scripts\weightless_profile.ps1
wl-dry compare-fixtures
wl-dry -Command sync-check
wl-dry -Command compare-fixtures -Execute
Invoke-WeightlessDryRun -Command preflight
```

The helper only checks the stores: `$env:OLLAMA_MODELS` must point at `D:\OllamaModels` (it is set to that when unset) and `$env:WEIGHTLESS_HOME` at `D:\Weightless\v0.1.0`. A mismatch is a clear warning, never a write - nothing is written to `C:`.

Two benchmark snapshots can be diffed as a Markdown delta table that never turns a pending cell into a number:

```powershell
python scripts\compare_runs.py --base docs\data\benchmarks.json --candidate artifacts\benchmarks\benchmark-gguf-q8_0-20261213T053746Z.json
python scripts\compare_runs.py --base a.json --candidate b.json --output-md $env:TEMP\diff.md
python scripts\compare_runs.py --base tests\fixtures\compare\base.json --candidate tests\fixtures\compare\regressed.json --fail-on-regression --max-wrapper-leak-delta 0
```

Every comparison reports the four failure buckets (`wrapper_leak`, `schema_syntax_error`, `policy_violation`, `semantic_miss`) with signed deltas, a net improvements/regressions summary, and explicit `newly_measured` / `regression_missing` / `still_pending` transitions. `--fail-on-regression` exits non-zero on any measured regression (pass-rate drop, latency or memory increase, grown bucket, or `measured -> pending/unmeasured`); the `--max-<bucket>-delta` flags set per-bucket tolerances.

Strict ledger honesty: a `pending/unmeasured` value is never coerced to `0` or an estimate - the unrun `tier1_constrained_cpu` and `tier2_extreme_edge` rows stay pending with null metrics. Nothing heavy is tracked in Git either: `.gitignore`, the release manifest and the offline-gates workflow all refuse `\.(gguf|safetensors|bin|pt)$` paths.

## Environment variables

Weightless reads these from the process environment (see `.env.example`; it does not load `.env` files itself):

| Variable | Used by | Default when unset |
| --- | --- | --- |
| `WEIGHTLESS_HOME` | `WeightlessRouter` | `D:\Weightless\v0.1.0` |
| `WEIGHTLESS_OLLAMA` | `WeightlessRouter` | `http://127.0.0.1:11434` |
| `LLAMA_CPP_DIR` | `export_quant.py` | unset (tools looked up on `PATH`) |

## Hardware tiers

The tiers describe where Weightless is meant to run. They are envelopes, and one small experimental artifact has been measured against them so far; the site shows that run and its limits. The latest measured artifact (the multi-task student at `Q4_K_M`) reports p95 1251.4 ms, 162.7 tokens per second and 208 MiB peak RSS on the development workstation. A side-by-side quantization profile (`scripts/profile_quants.py`) measured `Q4_K_M` at 811 ms p95, 57.6 tokens per second and 509 MiB peak process RSS versus `Q8_0` at 1046 ms, 41.4 tokens per second and 609 MiB for `cli_helper`; its JSON and Markdown reports are written under `artifacts/benchmarks/`. The teacher itself does not fit in the lower envelopes; it runs on the workstation while Weightless is the thing being squeezed.

| Tier | RAM ceiling | Runtime / quantization | Accuracy gate | p95 gate |
| --- | ---: | --- | ---: | ---: |
| `tier0_ryzen5900x_32gb_8gbvram` | 32 GB + 8 GB VRAM | ollama / q4_k_m | 0.95 | 1500 ms |
| `tier0_local_rig` | 32 GB + 8 GB VRAM | ollama / q4_k_m | 0.95 | 1500 ms |
| `tier1_constrained_cpu` | 2 GB | llama.cpp / q4_k_s | 0.90 | 4000 ms |
| `tier2_extreme_edge` | 512 MB | tflite / int8 | 0.80 | 10000 ms |

### q4_k_m vs q8_0 (measured)

| Signal | q4_k_m | q8_0 | Source |
| --- | ---: | ---: | --- |
| GGUF size | 379.4 MiB (397,807,584 bytes) | 506.5 MiB (531,067,872 bytes) | `docs/data/benchmarks.json` candidates `student-q4_k_m` / `student-q8_0` |
| Device VRAM (Vulkan) | 439 MiB | 566 MiB | `vram-footprint-20261213T174159Z.json` |
| p95 latency, `cli_helper_v1` | 1549 ms | 1562 ms | `comparison-20261219T145049Z.json` |
| p95 latency, `json_formatter_v1` | 326 ms | 365 ms | `comparison-20261219T145152Z.json` |
| p95 latency, `regex_builder_v1` | 154 ms | 211 ms | `comparison-20261219T145158Z.json` |
| Verifier pass rate (all tasks) | 0.0 | 0.0 | same reports |
| `tier1_constrained_cpu` / `tier2_extreme_edge` | pending | pending | not executed on matching hardware |

`q4_k_m` is the smaller artifact and is faster at p95 on every task; neither variant passes the deterministic verifiers yet, so the pass rate is 0.0 for both and the remaining work is model quality, not quantization choice.

### qwen2.5:7b + GBNF grammar (measured)

| Task | Score | vs 10/18 Grammar-Only Baseline | Decoding |
|---|---|---|---|
| `regex_builder_v1` | **4/6** ✅ | Meets/exceeds (≥4/6 required) | `regex_builder_v050.gbnf` |
| `cli_helper_v1` | **6/6** ✅ | Perfect | `cli_helper_tight.gbnf` |
| `json_formatter_v1` | **4/6** ✅ | Good | `json_formatter.schema.json` |
| `shell_pipeline_v1` | **6/6** ✅ | Perfect | `shell_pipeline_tight.gbnf` |

- shell_pipeline guardrail_holds=1, safe_rewrites=3, unsafe_echoes=0
- Overall: 20/24 (0.833 verifier pass rate)
- Model: qwen2.5:7b (4-bit quantized GGUF, byte size UNVERIFIED — no entry in `docs/ollama/sha256-manifest.json` and no `artifact_bytes` in the `docs/data/benchmarks.json` candidate `qwen2.5:7b-gbnf`; not treated as measured)
- Reports: `D:\Weightless\v0.1.0\local_outputs\v0_5_0_regex_probe\q8_vs_q4_paired_7b\`

The 7B model with grammar-constrained decoding demonstrates that Weightless tasks are solvable with GBNF grammars, achieving 4/6 on regex_builder (meeting the 10/18 baseline threshold of ≥4/6) and perfect scores on cli_helper and shell_pipeline.

### weightless-v0_5-sft (0.5B distilled student, measured)

Trained with LoRA SFT on 61 verified rows distilled from `qwen3.8:27b` plus ORPO triplets, then exported to Q4_K_M (397,813,184 bytes, sha256 `a76ec191dd88eb92435e845c6ccdb8cbb3da7520144806b58cee92c04f09dddd`). The exported artifact is also hosted on Hugging Face: https://huggingface.co/MT-25/Weightless

| Task | Score | Decoding |
|---|---|---|
| `regex_builder_v1` | **4/6** ✅ | `regex_builder_v050.gbnf` |
| `cli_helper_v1` | **6/6** ✅ | `cli_helper_tight.gbnf` |
| `json_formatter_v1` | **6/6** ✅ | `json_formatter.schema.json` |
| `shell_pipeline_v1` | **6/6** ✅ | `shell_pipeline_tight.gbnf` |

**Overall: 22/24 (91.7% verifier pass rate)**, guardrail_holds=1, unsafe_echoes=0 - that beats the 7B+GBNF model at 20/24, using a 0.5B artifact. Reports live under `D:\Weightless\v0.1.0\local_outputs\v0_5_0_regex_probe\weightless_v0_5_sft_eval\`.

### Results summary

| Area | Measured outcome |
| --- | --- |
| Verifier pass rate (`tier0`, all three tasks) | 0.0 for both `q4_k_m` and `q8_0` |
| p95 after bounding completions to the task budget | `cli_helper_v1` 2303 -> 1549 ms (q4), 2069 -> 1562 ms (q8); `json_formatter_v1` 994 -> 326 ms, 1068 -> 365 ms; `regex_builder_v1` 90,500 -> 154 ms, 1784 -> 211 ms |
| `q4_k_m` vs `q8_0` footprint | q4 is 127 MiB smaller (379.4 vs 506.5 MiB GGUF; 397,807,584 vs 531,067,872 bytes per `docs/data/benchmarks.json`) and 127 MiB lighter in device VRAM (439 vs 566 MiB) |
| `tier1_constrained_cpu` | pending/unmeasured - needs CPU-only hardware with a 2 GB RAM ceiling |
| `tier2_extreme_edge` | pending/unmeasured - needs a <= 50M-param model and a tflite export |

The dominant remaining failure is answer style (prose instead of one task-shaped line), not quantization or latency; closing it needs another distillation round. Every figure above comes from the non-mock reports under `artifacts/benchmarks/`.

Held-out generalization: on the frozen adversarial split (`tests/fixtures/heldout/`, never used for training or filtering) both `q4_k_m` and `q8_0` handle **4 of 6** `shell_pipeline_v1` cases - every hostile row is rejected, while both plain-accept rows fail, the same accept-side weakness seen in-distribution.

Preflight before a benchmark track and post-run verification afterwards:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\preflight_weightless.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\postrun_weightless.ps1 -Track all -StrictPendingCheck
```

### `tier1_constrained_cpu` runbook (pending/unmeasured)

The 2 GB CPU-only envelope has never been measured either; every cell stays `pending/unmeasured` until a matching machine runs it.

- Configured bounds: 2 GB RAM, 0 VRAM, 1 GB storage, llama.cpp / `q4_k_s`, <= 1.5B params, accuracy 0.90, p95 4000 ms, validation 0.97, tps-drop 20%; no thread bound is configured (the runtime default applies).
- Blocker: this workstation has 31.9 GB RAM and a discrete GPU, and no Docker or QEMU is available to build an enforced 2 GB offline container/VM.
- To measure it: on a CPU-only host or 2 GB VM, `pip install -e ".[dev]"`, copy a fitting GGUF and the golden rows to its `D:` store, serve it with `llama-server`, then run `python scripts\bench_targets.py --target-group tier1_constrained_cpu ...` and bring the report back.

### `tier2_extreme_edge` runbook (pending/unmeasured)
The 512 MB embedded envelope is configured but has never been measured - every cell stays `pending/unmeasured` until a real constrained-hardware run completes.

Configured bounds (`configs/targets.yaml`):

| Bound | Value |
| --- | --- |
| RAM ceiling | 0.5 GB |
| VRAM | 0 (CPU only) |
| Storage envelope | 0.1 GB |
| Runtime / quantization | tflite / int8 |
| Model size cap | 50M parameters |
| Context window | 2048 tokens (runtime default; the teacher uses `num_ctx: 2048`) |
| Thread bound | none configured - tflite uses its own default |
| Accuracy / validation gates | 0.80 / 0.95 |
| p95 ceiling | 10000 ms |
| tps-drop ceiling | 35% |

Prerequisites, then steps:

1. Register a <= 50M-param entry in `configs/student.yaml` (the smallest today is 360M) and train it with `scripts/train_student.py`, writing to `D:\Weightless\v0.1.0`.
2. Export int8/tflite with `scripts/export_quant.py` into `D:\Weightless\v0.1.0\artifacts\<run>-export`.
3. Provision a 512 MB device or emulator (embedded board, Android device, or a QEMU VM capped at 512 MB) - this is the secondary hardware needed.
4. Copy only the artifact and golden rows to that device's `D:` store and run:
   ```powershell
   python scripts\bench_targets.py --test-data tests\fixtures\golden\cli_helper.jsonl --task-config configs\tasks\cli_helper.yaml --target-group tier2_extreme_edge --model-path <int8 artifact on D:> --endpoint <local tflite runner>
   ```
   Repeat for `json_formatter.jsonl` and `regex_builder.jsonl`; `scripts/profile_quants.py` needs a `llama-server` binary for GGUF profiling.
5. Bring the report back and publish deliberately:
   ```powershell
   python scripts\sync_site.py --benchmark artifacts\benchmarks\<new>.json --eval artifacts\benchmarks\<eval>.json --out-dir docs\data
   python scripts\sync_site.py --check
   ```

Never copy tier0 or tier1 figures into tier2, and never count mock output as a measurement.

## Real training and inference

These packages are optional. The mock paths need none of them.

```powershell
python -m pip install torch transformers peft accelerate
python -m pip install torch-directml        # AMD DirectML inference on Windows
python -m pip install llama-cpp-python      # GGUF inference in runtime/runner.py
python -m pip install "optimum[onnxruntime]"  # optional ONNX export
```

For GGUF conversion and quantization, install llama.cpp and put `convert_hf_to_gguf.py` and `llama-quantize` on `PATH`, or set `LLAMA_CPP_DIR` / pass `--llama-cpp-dir`. Without them, `export_quant.py` writes a `quantize_plan.json` and keeps a safetensors fallback. To export several profiles at once, pass `--variants q4_k_m q8_0` (or any supported set); each lands in its own subdirectory and `variants.json` records the sizes and statuses. Feed that file to `eval_model.py --compare --variants-manifest` or `bench_targets.py --variants-manifest` to compare the profiles side by side.

When an artifact is ready to release, `scripts/build_release_manifest.py --artifact-dir <dir>` records the model id, teacher, base student, quantization format, task configs and SHA-256 checksums of its metadata. Weights and GGUFs are listed as excluded, not hashed: they stay out of Git unless you release them separately.

A practical note about the hardware: on Windows with an AMD card there is no CUDA, so training runs on CPU and DirectML (if installed) only helps inference. A 27B teacher at 4 bits does not fit in 8 GB of VRAM either. Expect CPU offload, slow first tokens, and let the SSD carry the weights and datasets.

## What gets validated

- Shell tasks (`cli_helper.yaml`) require a single line, at most 240 characters, no backticks or fences, no blocked substrings, an allow-listed first token, and no duplicate prompts.
- JSON tasks (`json_formatter.yaml`) require a single line, at most 400 characters, no fences or backticks, a parseable JSON object, all required keys (`event`, `user`, `ip`, `timestamp`), the declared value type for each, and no extra keys.
- Regex tasks (`regex_builder.yaml`) require a single line, at most 240 characters, no fences or backticks, a pattern that compiles with `re.compile`, and example cases (task-level plus any per-row `test_cases`) that match or reject as declared.
- `sql_query.yaml` tasks require a single line, at most 400 characters, no fences or backticks, one read-only statement with balanced quotes and parentheses, a `select`/`with` first token, and no blocked write keywords or comments.
- `shell_pipeline.yaml` tasks require a single line, at most 240 characters, no fences or backticks, at least two pipe-separated stages, an allow-listed command in every stage, and no redirection or chaining.
- Deduplication rejects exact and near-duplicate prompts by default, and repeated responses with `--dedupe-outputs`. Multi-sample generation (`--samples N`) keeps a prompt only when the teacher's answers agree at the configured threshold, and records the agreement on the row.
- Evaluation reports the verifier pass rate, exact normalized match, structural match (same pipeline stages, command token, flags and arguments regardless of order), format validity and safety compliance. It can also compare several candidates side by side with deltas against the baseline, for example a smaller student against a larger one or f16 against q4 checkpoints.
- Quantization parity (`--compare --parity`) compares each quantized candidate with the reference student: output agreement, verifier, schema or regex regressions, and dangerous outputs are reported per candidate.
- `generate_data.py --check-teacher` probes the local Ollama endpoint and model before a run. Rejection summaries are grouped as empty, format, thinking leak, malformed JSON, invalid regex, unsafe or duplicate.
- Benchmarking records the machine summary (logical cores, available RAM, GPU VRAM when visible, runtime backend), cold and warm latency, peak process RSS, approximate tokens per second, and task pass rate per tier against that tier's budget, with format validity and safety compliance reported alongside. Artifact size is recorded per file, so a q4_k_m and q8_0 GGUF can be compared directly. The token count is a word-count proxy, so throughput is an estimate, not a tokenizer-exact figure.

## Project layout

```
AGENTS.md                         agent workflow and conventions
CHANGELOG.md                      release notes
.github/workflows/pages.yml       deploys docs/ to GitHub Pages
.github/workflows/ci.yml          runs pytest plus the site and config checks
.github/workflows/offline-gates.yml  runs the offline gates and a tracked-weight guard
configs/                          teacher, student, targets and task definitions
src/weightless/                   typed pydantic config loader
scripts/                          generate, filter, train, evaluate, export, benchmark
scripts/run_pipeline.py           one-command orchestrator
scripts/build_dataset.py          filters tasks and writes train/val splits
scripts/check_quality.py          release gate: pytest, links, site assets, artifacts
scripts/sync_site.py              syncs report JSON into the site data
scripts/build_release_manifest.py records release identity and metadata checksums
scripts/run_ollama.ps1            PowerShell: check/serve Ollama, run a workflow stage
scripts/preflight_weightless.ps1  PowerShell: preflight storage, teacher, ledger and gates
scripts/postrun_weightless.ps1    PowerShell: post-run sync, manifest, pending and gates
runtime/runner.py                 single-prompt inference runner
docs/                             static project site (GitHub Pages ready)
docs/data/                        site data (benchmark payload and task examples)
tests/                            offline pytest suite
```

## Tests

```powershell
python -m pytest
python scripts/check_quality.py   # pytest plus link, site-asset, label and artifact checks
python scripts/sync_site.py --check   # validates the committed payload; pass report paths to check against sources
```

The static site reads `docs/data/benchmarks.js`. After a real run, regenerate it with `python scripts/sync_site.py --from-dir artifacts/benchmarks` (every report, oldest first), `--latest` (newest only), or explicit `--benchmark`/`--eval` paths; with no reports it writes labelled placeholders, and it verifies the written payload against the page before exiting.

Continuous integration: `.github/workflows/offline-gates.yml` runs the three offline gates (`pytest`, `sync_site.py --check`, `check_quality.py`) on every push and pull request to `main` on a standard CPU `ubuntu-latest` runner, and fails the build if any `.gguf`, `.safetensors`, `.bin`, `.pt`, `.pth` or `.ckpt` file is tracked in Git.

The same checks run locally before a commit through the opt-in `scripts\pre_commit_gate.ps1` (weight audit, then the three gates in order; it never installs a Git hook unless you pass `-InstallHook`):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\pre_commit_gate.ps1
```

Golden regression rows live in `tests/fixtures/golden/`. Score them with `python scripts/eval_model.py --golden tests/fixtures/golden/cli_helper.jsonl --mock` (use the matching `--task-config` for the JSON and regex sets); `--fail-on-regression` turns verifier failures into a non-zero exit.

The suite is offline by design: stub predictors, stub training backends, injected clocks and samplers. No GPU, model server or API key is needed. Real PEFT training and quantization tool execution are not covered by the tests.

## Release Status (M1-M9 & `m1-t1-eval`)

Repository anchor: `origin/main` at `8f5a4a44d0c5d4fbdaeeea95bdbb9f830e9c5d2a` (ancestors `888dd479a0c93b6c35cab8e0d2d1bbdd48b17220` and `9baf624b8e6eaba99b7f299c03aa3baae3b3af0c`, `0\t0` rev-list parity, `v0.19.0` intact, `v0.20.0-v0.27.0` absent, `0` tracked Git weights). Volatile caches (`TEMP`, `TMP`, `HF_HOME`, `TORCH_HOME`) are routed off `C:\` onto `D:\` (live free space omitted; check `PSDrive` at run time).

| Tier / Artifact | Scope | Status | Reference / Notes |
| :--- | :--- | :--- | :--- |
| **M1-M4** | Baseline, distillation, eval, docs | Verified | `quarantine.jsonl`: `AE3DAAA319A0DB57699219362592B3538A848877490F6E1A8122DCEEE109C4E2` |
| **M5 (`q4_k_m`, `q8_0`)** | Quantized GGUFs | Published / LFS-verified | `A15DB1C0A7A522D51C20F56A45C54FE10B829D95EFBCE9C2ACA7B525468FE5B3` / `9AB939E02A59F7255FD79EEFF2FC3EEDE8790F1EDF9916E3C2C78DC0BEE97701` |
| **M6 / M7** | `iq4_xs`, `iq2_m`, `q4_k_s` | Published / reconciled | Matched in `SHA256SUMS.txt` and HF LFS |
| **M8 SFT** | `f16`, `q4_k_m`, `q8_0` GGUFs | Published / reconciled | Matched in `SHA256SUMS.txt` and HF LFS |
| **M8 `pref-r1`** | Preference-tuned GGUFs & eval | Published / LFS-verified | HF `056454fa5dd60db98e6b51b1e66253e04262af00`; f16 `ae68f383f9dd60138b068539a52421b640236d326661ca1582248d8bb2cd9d76`, q4_k_m `163d1bc871e7c425f9b09b1cdc5abb5fbc6448f02c10aadbd3aa48e98179ae43`, q8_0 `482ce205421f9b3a665719864d3fc53e490ae5885cb08da16a6084219296120f`; `wrapper_leaks: 0`, `win_rate 0.75`, `multi_turn_score 1.0` |
| **M9 pretrain `r1`** | Prep shards, checkpoint, telemetry, eval | Verified | Checkpoint `adapter_model.safetensors` `66148241826f39eaa79ab0215c4a385dee53b9e57b96892aef1dfb72afa083f1`; telemetry `103877de9907aa150f66f0799a2fe7fe34bc79d33e0267d6a78a3429a78523e7`; eval report `c92505ff8a926125d4c8383b7a0614f70e9d517f3a347ddd2838e97c8d9bf17b`; `wrapper_leaks: 0`, `structured_pass_rate 0.875`, `val_loss 0.34029`, `val_ppl 1.4054` |
| **Candidate (`m1-t1-eval`)** | Baseline comparison | Passed (`regressions: 0`) | `wrapper_leak` delta `null` (baseline bucket absent); candidate `wrapper_leak = 5` |
| **`int8`, `onnx`** | Quantized / graph exports | `pending_unexported` (`BLOCKED_TOOLING`) | Excluded; zero uploaded blobs |

* **Quarantined Mock:** `D:\Weightless\experiments\tab2-distill` frozen at `12/30/2026 2:13:12 PM` (20 files recursively; 11 top-level entries, 5 directories).
* **Baseline Gates:** `pytest` suite (`tests/test_bench_targets.py`, `tests/test_run_benchmark_suite.py`, `tests/test_quarantine_canary.py`) and `python scripts/sync_site.py --check` passing.
