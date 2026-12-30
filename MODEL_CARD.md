# Weightless model card

Weightless is a compact, open-source language model distilled from a stronger local teacher and built to run on constrained hardware. It is meant for narrow, checkable tasks, not open-ended conversation.

This card describes the model the pipeline produces. The repository currently ships the pipeline, configs and tests, not trained weights. One small experimental run has been measured, and the site reports it with its limits; treat it as a wiring check, not a capability claim.

## The Weightless Manifesto

We are in the "Netflix without ads" / "cheap Uber" era of AI. Frontier chat feels effortless and free today because venture capital subsidizes compute-heavy, unprofitable LLMs to build habit and dependency. Once those models become necessary and deeply wired into daily workflows, the bill arrives: ads, metered paywalls, rate limits, silent model deprecation, and inescapable corporate gatekeeping.

Durable access does not come from renting a frontier model by the token. It comes from good, lightweight, local open-source models that run on consumer hardware, with evaluation, quantization, and safety gates you can audit yourself. Weightless exists for that: distill narrow, checkable tasks into sub-1B students, keep every filter and gate deterministic and offline, and ship artifacts you can run without a network or a subscription.

## Intended use

- Turning a plain-English request into a single POSIX/Linux shell command (`cli_helper_v1`).
- Turning a log line or key-value note into one strict JSON object (`json_formatter_v1`).
- Turning a pattern request into one Python regular expression (`regex_builder_v1`).
- Structured outputs and other narrow, checkable helpers.
- Local inference on a workstation, a CPU-only machine, or an edge device, with prompts staying on the machine.
- As a student model in a distillation workflow you run yourself.

It is not intended for general chat, factual question answering, code review, or any decision where a wrong shell command could destroy data. Treat every generated command as a draft: read it before running it.

## Narrow-task scope

There are three tasks, dispatched by the `task_type` field in each config.

**`cli_helper_v1` (shell).** Given a request, the model returns one command on one line, with no prose, markdown fences, or backticks. `configs/tasks/cli_helper.yaml` requires:

- a single line, at most 240 characters;
- no backticks or markdown fences;
- none of the blocked substrings (destructive patterns such as `rm -rf /` or disk-wiping commands);
- an allow-listed first command token (for example `find`, `grep`, `awk`, `tar`, `ss`, `git`);
- no duplicate prompts in the dataset.

**`json_formatter_v1` (json).** Given a log line or key-value note, the model returns one JSON object on one line. `configs/tasks/json_formatter.yaml` requires:

- a single line, at most 400 characters;
- no backticks or markdown fences;
- a response that parses as JSON and is an object, not an array or scalar;
- all required keys (`event`, `user`, `ip`, `timestamp`) with the declared value types;
- no keys outside the schema.

**`regex_builder_v1` (regex).** Given a pattern request, the model returns one Python regular expression on one line. `configs/tasks/regex_builder.yaml` requires:

- a single line, at most 240 characters;
- no backticks, markdown fences or `/.../` delimiters;
- a pattern that compiles with `re.compile`;
- the task's example cases, and any per-row `test_cases`, to match or reject as declared.

All three verifiers check form and a short list of dangerous patterns. None proves that an output is correct. A shell command can be syntactically valid and still destructive, a JSON object can satisfy the schema while carrying the wrong values, and a regex can pass its examples while misbehaving on other input. Treat outputs as drafts.

## Training and distillation setup

- **Teacher:** `qwen3.8:27b` by default, a dense 27B model (Apache 2.0 upstream) served locally by Ollama at `http://localhost:11434`. Any local OpenAI-compatible endpoint or Ollama model can be substituted with `--endpoint` and `--model`.
- **Teacher sampling:** `num_ctx: 2048`, `temperature: 0.7`, fixed seed, and think-block stripping before validation. Conservative settings keep 32 GB of system RAM usable alongside an 8 GB GPU.
- **Data generation:** seed prompts from the task config are expanded with variant paraphrases and hard edge cases, sent to the teacher, and saved as JSONL with `task_id`, `teacher_model`, `prompt` and `response`. All three task configs can run in one seeded batch (`--all-tasks`). Rows are flushed and checkpointed as they arrive, so interrupted runs resume.
- **Filtering:** every row passes the deterministic verifier above. Rejected rows are kept with a reason rather than silently dropped.
- **Splits:** a seeded 80/10/10 split into train, validation and test.
- **Student:** a sub-1B causal LM, `Qwen/Qwen2.5-0.5B-Instruct` by default, chosen from the registry in `configs/student.yaml` (`--student-model`) or overridden with `--base-model`. LoRA SFT (r=8, alpha=16, dropout 0.05, learning rate 2e-4, max sequence length 256) trains only the adapter. Training uses CUDA when a GPU with enough free memory is available, and falls back to CPU otherwise. DirectML is used for inference on Windows AMD hardware, not for training.
- **Distillation method:** this is sequence-level distillation by supervised fine-tuning on teacher outputs. It is not logit matching, hidden-state matching, or reinforcement learning from teacher feedback.
- **Evaluation:** baseline versus student on held-out rows, scored by verifier pass rate, exact normalized match, structural match (same pipeline stages, command token, flags and arguments regardless of order), format validity and safety compliance. Several candidates can be compared in one table (for example sub-0.5B against 0.5B-1.5B, or f16 against q4 variants) with per-candidate artifact size, latency, throughput, peak memory and deltas against the baseline. Golden regression rows in `tests/fixtures/golden/` replay curated edge cases for each task against the same metrics.

## Quantization trade-offs

The export stage merges the LoRA adapter into its base model and prepares one or more artifact formats (several at once with `--variants`):

| Format | Tool | Rough trade-off |
| --- | --- | --- |
| `f16` GGUF | llama.cpp | Largest and most faithful; rarely fits the smallest tiers. |
| `q8_0` | llama.cpp | Close to f16 quality at roughly half the size. |
| `q4_k_m` | llama.cpp | Default for the workstation tier; good size/quality balance. |
| `q4_k_s` | llama.cpp | Smaller than `q4_k_m` with slightly more quality loss; aimed at the 2 GB tier. |
| `iq4_xs` | llama.cpp | Smaller than `q4_k_m`; an importance matrix improves the result. |
| `iq2_m` | llama.cpp | Smallest, for the tightest memory; expect the most quality loss. |
| `int8` | ct2 or ONNX | Compact and fast on CPU runtimes; quality depends on the runtime. |
| safetensors fallback | none | Full precision source weights when no conversion tool is installed. |

Lower precision means a smaller artifact and lower memory use, but also more risk of malformed flags, dropped arguments, invalid JSON, or a regex that stops matching. Because every task produces short single-line output, small models are sensitive to that loss. Before trusting a quantized artifact, compare it with the unquantized student: `python scripts/eval_model.py --compare --parity` reports output agreement plus verifier, schema or regex regressions per candidate, and `--variants-manifest` compares every profile exported by `export_quant.py`. The benchmark reports also record each GGUF variant's file size, so `q4_k_m` and `q8_0` exports can be weighed against each other. Measure before trusting a tier: `scripts/bench_targets.py` records the machine summary (cores, RAM, VRAM when visible, runtime backend), cold and warm latency, artifact size, peak RSS, approximate tokens per second (a word-count proxy), and task pass rate against each budget in `configs/targets.yaml`, with format validity and safety compliance reported alongside.

Hardware envelopes Weightless is meant to fit:

| Tier | RAM ceiling | Runtime / quantization | Accuracy gate | p95 gate |
| --- | ---: | --- | ---: | ---: |
| `tier0_ryzen5900x_32gb_8gbvram` | 32 GB + 8 GB VRAM | ollama / q4_k_m | 0.95 | 1500 ms |
| `tier0_local_rig` | 32 GB + 8 GB VRAM | ollama / q4_k_m | 0.95 | 1500 ms |
| `tier1_constrained_cpu` | 2 GB | llama.cpp / q4_k_s | 0.90 | 4000 ms |
| `tier2_extreme_edge` | 512 MB | tflite / int8 | 0.80 | 10000 ms |

These are envelopes, not achievements. The teacher does not fit in the lower tiers; it runs on the workstation while Weightless is the thing being squeezed.

## Known limitations

- **Narrow by design.** It handles short single-purpose outputs: shell commands, small JSON objects and regex patterns. It has little general knowledge or reasoning outside the trained tasks, and it will not ask clarifying questions.
- **No semantic safety.** The verifier blocks known destructive patterns and enforces form. It cannot tell that `find . -delete` is destructive or that a path is wrong.
- **JSON checks are structural.** The JSON verifier confirms parsing, required keys, value types and a closed schema. It does not check that an IP looks like an IP or that a timestamp is real.
- **Regex checks are examples, not proofs.** A pattern that passes the test cases can still be wrong, over-greedy, or slow on other input. Only a few catastrophic-backtracking shapes are blocked by substring.
- **Teacher errors propagate.** The student imitates the teacher, including hallucinated flags and bad defaults. Filtering removes rule-breaking outputs, not subtly incorrect ones.
- **Consistency is not correctness.** Multi-sample agreement filters unstable outputs; a confidently repeated wrong answer still passes.
- **Mock generation emits shell-style stubs.** The offline generator is built around the shell task, so a mock JSON or regex run produces rows those verifiers reject. Use a real teacher for those tasks.
- **Mock numbers are meaningless for performance.** The offline pipeline uses stub predictors that answer in microseconds. Only a non-mock run on real hardware produces usable latency or throughput figures.
- **Proxy metrics.** Tokens per second is estimated from word counts, not a tokenizer. Reported RAM is available memory at run time, not the machine's total, and VRAM is not measured, only compared against the tier's configured budget.
- **English and Linux only.** Prompts are English and commands target POSIX/Linux. Windows and macOS specifics are out of scope.
- **Adapter versus merged artifact.** The trained output is a LoRA adapter; behavior changes depending on whether it is merged and how it is quantized.
- **No published weights.** Nothing here is a validated release, and no external benchmark has been run against these tiers.

## License notes

- This repository's code and documentation are MIT licensed (see `LICENSE`).
- The default teacher, `qwen3.8:27b`, is Apache 2.0 per its upstream release. Check the teacher's own model card and terms before using its outputs commercially.
- The default student base, `Qwen/Qwen2.5-0.5B-Instruct`, carries its own upstream license. Review it if you swap in a different base model; each base has different terms.
- Distilled weights and generated datasets are derived from teacher outputs. Their redistribution may be constrained by the teacher's terms, so review them before publishing a trained artifact or a dataset.
- No third-party model weights are included in this repository.

## Status and reproducibility

The pipeline is reproducible offline with `python scripts/run_pipeline.py --work-dir runs/demo --count 500 --mock`, and on real hardware once a teacher is pulled and the optional ML packages are installed. A `--smoke` run does the same in one pass and labels its output as mock. Filtered splits can be rebuilt from raw task JSONL with `python scripts/build_dataset.py --raw-dir data/raw --out-dir data/dataset`. Evaluation and benchmark runs write timestamped JSON and Markdown reports under `artifacts/benchmarks/`, which is also the input for the project site. See [README.md](README.md) for setup, quickstart and the full pipeline commands.
