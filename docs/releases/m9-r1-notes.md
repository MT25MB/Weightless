# M9 Pretrain r1 Release Notes

- **Date:** 2027-01-02
- **Track:** M9 pretrain (`m9-pretrain`), run `r1`
- **Repository anchor:** `origin/main` at `8f5a4a44d0c5d4fbdaeeea95bdbb9f830e9c5d2a` (ancestors `888dd479a0c93b6c35cab8e0d2d1bbdd48b17220` and `9baf624b8e6eaba99b7f299c03aa3baae3b3af0c`, `0\t0` rev-list parity)

## Prep shards (`m9-prep`)

| File | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `m9_train.jsonl` | 131 | 1,448,223 | `31e36523c918319781838d9b8d791f81830648f83aa81135d8ef0cacdf8bbd98` |
| `m9_val.jsonl` | 8 | 41,665 | `da5c63dbbfb106048d1f1d011edfe012547e17ddd407601ed03f39adbafbfb5d` |
| `m9_prep_report.json` | n/a | 1,457 | `06a4ec9e8417162401e2d62c15569cb6ef73741f4255a381b44d6f45bdc95250` |

## Pretrain r1 checkpoint (`checkpoints/r1`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `adapter_model.safetensors` | 4,350,392 | `66148241826f39eaa79ab0215c4a385dee53b9e57b96892aef1dfb72afa083f1` |
| `adapter_config.json` | 1,310 | `d01de6d8d8631187d148950314cf0efe3d213f75e2abc399cf623dc9953745b7` |
| `chat_template_spec.json` | 629 | `bcdd6d423269faa4256f08359f8a3735e026a3f08ab5726ed567704dbb0df2da` |
| `tokenizer.json` | 11,421,896 | `9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa` |
| `tokenizer_config.json` | 4,893 | `5fd4cea2574beb6b70ba31582179880d331b723f5b5119ee67c29d45b983f7be` |

Checkpoint contents: 11 non-empty files, 20,237,042 bytes total.

## Telemetry (`logs/pretrain_r1_run.json`)

- `sha256`: `103877de9907aa150f66f0799a2fe7fe34bc79d33e0267d6a78a3429a78523e7`
- `status`: `M9_PRETRAIN_COMPLETE`; `seed`: 42
- `steps_completed`: 8 (budget max_steps 8, grad_accum 2, batch_size 1, lr 0.0002, max_seq_len 640)
- `train_loss`: `0.4676`; `val_loss`: `0.290428`; loss trajectory of 8 finite values
- `elapsed_s`: 53.47

## Evaluation r1 (`eval/r1/m9_eval_report.json`)

- `m9_eval_report.json` sha256: `c92505ff8a926125d4c8383b7a0614f70e9d517f3a347ddd2838e97c8d9bf17b`
- `m9_eval_shards.json` sha256: `68079fa1fe7370bd4758575545258e57e1d30a871ed8012c94d09e458c732c3d`
- `wrapper_leaks`: `0`
- `structured_pass_rate`: `0.875` (val general_chat schema check; diagnostic structured slice pass rate `1.0`)
- `val_loss`: `0.34029`; `val_ppl`: `1.4054`; `win_rate`: `0.75`
- Checkpoint hash linkage: `adapter_model.safetensors` and `pretrain_r1_run.json` match the eval report

## Preserved baselines

- M5: `q4_k_m` `A15DB1C0A7A522D51C20F56A45C54FE10B829D95EFBCE9C2ACA7B525468FE5B3`, `q8_0` `9AB939E02A59F7255FD79EEFF2FC3EEDE8790F1EDF9916E3C2C78DC0BEE97701`
- M6: `iq4_xs` `dacf38b38b7d8d968bd63061e6e3722c59d07696aa2e3a6eb758d1dab9c846d1`, `iq2_m` `670a6e24e55e5ddfeaf230fc34b4241207a7fe37b268f7c2ab3bd8413e831cf5`
- M7: `q4_k_s` `32f4420d0e9296b2011970da70299ee886b9de5e7e1af2d44608ab32788c599d`
- M8 SFT: `f16` `71e24c37ddc5c9bb27cd84c8284df717633ba0249045a8fe7d04657460cb5b20`, `q4_k_m` `4caff1f8e2408dde62f36ff6093ecf1320680ffb52355765f297139dd7a87e33`, `q8_0` `6f33d7824904e7be61a730a04e0c87f711f475f35b9ff214c7038f35d2242e7e`
- M8 pref-r1: `f16` `ae68f383f9dd60138b068539a52421b640236d326661ca1582248d8bb2cd9d76`, `q4_k_m` `163d1bc871e7c425f9b09b1cdc5abb5fbc6448f02c10aadbd3aa48e98179ae43`, `q8_0` `482ce205421f9b3a665719864d3fc53e490ae5885cb08da16a6084219296120f`

## Pending tiers

`int8` and `onnx` remain `pending_unexported` (`BLOCKED_TOOLING`); no int8/onnx blobs are uploaded.

## Immutability anchors

- `quarantine.jsonl` SHA-256: `AE3DAAA319A0DB57699219362592B3538A848877490F6E1A8122DCEEE109C4E2`
- `tab2-distill` frozen at `12/30/2026 2:13:12 PM` (20 files recursively; 11 top-level entries, 5 directories)
- Tags: `v0.19.0` intact; `v0.20.0`-`v0.27.0` absent; 0 tracked Git weights
- Baseline gates: `python scripts/sync_site.py --check` and `pytest` (`tests/test_bench_targets.py`, `tests/test_run_benchmark_suite.py`, `tests/test_quarantine_canary.py`) passing
