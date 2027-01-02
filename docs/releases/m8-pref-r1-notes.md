# M8 Chat Preference-Tuning Release Notes (pref-r1)

- **Date:** 2027-01-01
- **Track:** M8 general-purpose chatbot (`m8-chat`)
- **Repository anchor:** `origin/main` at `888dd479a0c93b6c35cab8e0d2d1bbdd48b17220` (ancestor `9baf624b8e6eaba99b7f299c03aa3baae3b3af0c`, `0\t0` rev-list parity)
- **HF remote commit:** `056454fa5dd60db98e6b51b1e66253e04262af00` (supersedes `158100f0241548b250f7f554a216d6d12d99efd1`)

## Preference-tuned GGUF exports (pref-r1)

Quantized from `D:\Weightless\artifacts\m8-chat\checkpoints\pref-r1` and uploaded to
`MT-25/Weightless`. Remote LFS OIDs match `D:\Weightless\artifacts\m8-chat\gguf\pref-r1\SHA256SUMS.txt`.

| Quant | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| f16 | `weightless-chat-pref-r1-f16.gguf` | 994,156,576 | `ae68f383f9dd60138b068539a52421b640236d326661ca1582248d8bb2cd9d76` |
| q4_k_m | `weightless-chat-pref-r1-q4_k_m.gguf` | 397,813,248 | `163d1bc871e7c425f9b09b1cdc5abb5fbc6448f02c10aadbd3aa48e98179ae43` |
| q8_0 | `weightless-chat-pref-r1-q8_0.gguf` | 531,073,536 | `482ce205421f9b3a665719864d3fc53e490ae5885cb08da16a6084219296120f` |

## Preference evaluation (`pref_eval_report.json`)

- `wrapper_leaks`: `0`
- `win_rate`: `0.75` (6 wins out of 8 pairs); `mean_policy_logprob_margin`: `15.1522`
- `multi_turn_score`: `1.0` (held-out `val_general_chat`, n=8)
- `structured_pass_rate`: `1.0` on the diagnostic train slice (n=3; not held-out)
- Held-out slice counts: `general_chat` 8, `reasoning` 0, `structured_regression` 0

## Preference training (`pref_run.json`)

- Objective: DPO (`beta: 0.1`); init checkpoint: `lora-sft-r1`
- Steps completed: `8` (max_steps 8, epochs 1, lr 0.0001, grad_accum 2, max_seq_len 640, seed 42)
- `final_loss`: `0.49039`; `final_reward_margin`: `4.580231`
- `val_loss`: `0.248861`; `val_reward_margin`: `14.097358`

## Preference dataset digests

| File | Rows | SHA-256 |
| --- | ---: | --- |
| `prefs_train.jsonl` | 144 | `a8870a49c3da963bb3cc19bf12e7e59160462317090ea1caff0d66f86323dabc` |
| `prefs_val.jsonl` | 8 | `99470fb9c0d0cf6e27793ba874ae21b76f3596aeae4de090065121dbe4a16158` |

## Preserved prior tiers

- M5: `q4_k_m` `A15DB1C0A7A522D51C20F56A45C54FE10B829D95EFBCE9C2ACA7B525468FE5B3`, `q8_0` `9AB939E02A59F7255FD79EEFF2FC3EEDE8790F1EDF9916E3C2C78DC0BEE97701`
- M6: `iq4_xs` `dacf38b38b7d8d968bd63061e6e3722c59d07696aa2e3a6eb758d1dab9c846d1`, `iq2_m` `670a6e24e55e5ddfeaf230fc34b4241207a7fe37b268f7c2ab3bd8413e831cf5`
- M7: `q4_k_s` `32f4420d0e9296b2011970da70299ee886b9de5e7e1af2d44608ab32788c599d`
- M8 SFT: `f16` `71e24c37ddc5c9bb27cd84c8284df717633ba0249045a8fe7d04657460cb5b20`, `q4_k_m` `4caff1f8e2408dde62f36ff6093ecf1320680ffb52355765f297139dd7a87e33`, `q8_0` `6f33d7824904e7be61a730a04e0c87f711f475f35b9ff214c7038f35d2242e7e`

## Pending tiers

`int8` and `onnx` remain `pending_unexported` (`BLOCKED_TOOLING`); no int8/onnx blobs are uploaded.

## Immutability anchors

- `quarantine.jsonl` SHA-256: `AE3DAAA319A0DB57699219362592B3538A848877490F6E1A8122DCEEE109C4E2`
- `tab2-distill` frozen at `12/30/2026 2:13:12 PM` (20 files recursively; 11 top-level entries, 5 directories)
- Tags: `v0.19.0` intact; `v0.20.0`-`v0.27.0` absent; 0 tracked Git weights
- Baseline gates: `python scripts/sync_site.py --check` and `pytest` (`tests/test_bench_targets.py`, `tests/test_run_benchmark_suite.py`, `tests/test_quarantine_canary.py`) passing
