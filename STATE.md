# `stator` — Working State

**Updated:** 2026-12-09 (v0.17.0 shipped on `spark2` GB10)

## Current Focus
- **`v0.17.0` shipped & verified** on `main` (tag `v0.17.0`): 9 `SM121`/prefill/decode/batch optimizations kept behind `STATOR_NO_V17_*`, 6 losing/regressive candidates pruned cleanly via paired `A-B-B-A` + live `localeval`.
- **Headline `v0.17.0` live `localeval` (`spark2` GB10, `thinking=off`, `--spec off` / `--spec mtp`):**
  - **Prefill (`--spec off`):** `126t` **`686 tok/s`** (`0.18 s`, `+14.3%`), `1K` **`3,190 tok/s`** (`0.31 s`, `6,943` marginal, **`+23.3%`**), `4K` **`4,899 tok/s`** (`5,011` srv, `0.84 s`, **`+10.5%`**), `32K` (`33,891t`) **`4,727 tok/s`** (`7.17 s` TTFT, **`+18.7%`**).
  - **Decode (`c=1`):** `--spec mtp` `1K` **`122.5 tok/s`** (`123.5` srv, `180.5` peak, **`+10.9%`**), `4K` **`107.5 tok/s`** (`108.5` srv, `123.6` max, **`+11.5%`**), `122t` `117.2` (`181.6` peak); `--spec off` `126t` `132.5` (`92.7` srv), `1K` `89.3`, `4K` `80.7`, `32K` `79.0` (`79.5` srv).
  - **Batch (`--spec off`):** `c=4` **`125.9 tok/s`**, `c=16` **`163.1 tok/s`** (**`+7.4%`** vs `v0.16.0` `151.8`); `--spec mtp`: `c=4` `123.7`, `c=16` `154.3`.
  - **Accuracy & Parity:** **`GSM8K-50` = `0.980` (`49/50`, `102.9 s` wall, `149.5` inc. dec, `0` errors, `77.7%` accept `8,605/11,074`)**; **`KL21` `short 0.207363` / `long 0.123325`** (`0` nonfinite); **`T=0` `off == mtp` `Stage 2 c=1` `4/4` & `Stage 3` `c=1` `4/4` & `c=4` `4/4`**.

## Completed & Key Decisions (`v0.17.0`)
- **Kept Optimizations (`9`, each behind live `STATOR_NO_V17_*=1` rollback):**
  1. `MOE_DOWN_ARES` (`STATOR_NO_V17_MOE_DOWN_ARES`): Down W4A8 (`K=512`) A-resident in 32 KiB XOR-swizzled SMEM across 4 N-blocks/CTA (`REG:126 SHARED:46848 STACK:0 LOCAL:0`).
  2. `MOE_RAW_RING` (`STATOR_NO_V17_MOE_RAW_RING`): 3-stage `cp.async` raw NVFP4 nibble + scale ring (`REG:122 SHARED:31232 STACK:0 LOCAL:0`).
  3. `QSA_TAIL_FAST` (`STATOR_NO_V17_QSA_TAIL_FAST`): Start `qw4_qsa_tail_commit` at `max(0, accepted - 4)` (`REG:30 STACK:0 LOCAL:0`).
  4. `QSA_ROW512` (`STATOR_NO_V17_QSA_ROW512`): `kQsaPrefillRowBlock = 512` in QSA prefill (`~16 MiB` scores budget, 8x fewer launches).
  5. `FP8_COLD_TUNE` (`STATOR_NO_V17_FP8_COLD_TUNE`): Request 16 cuBLASLt heuristic candidates, never lock `tuned` untimed during graph capture, cold-L2 (`32 MiB` scrub) prewarm autotune (avoids `sm89_xmma` fallback).
  6. `HC_DROP_NORMED` (`STATOR_NO_V17_HC_DROP_NORMED`): `qw4_hc_norm_quant_inj` writes `F32 [R, HC]` `hc_rs` only (`-64 MB` DRAM traffic); `qw4_fp8row_epilogue_hc_mix_vec8<true>` recomputes normed (`ensure_normed` fallback via `qw4_hc_normed_from_rs`).
  7. `GDN_BF16WA` (`STATOR_NO_V17_GDN_BF16WA`): `qw4_gdn_chunk_prep_bf16_tc` packs `W`/`Aqk` in BF16 (`qw4gp_f2bf2`); `qw4_gdn_chunk_scan_bf16_tc` reads BF16 directly (0-bit identical).
  8. `HS_B16` (`STATOR_NO_V17_HS_B16`): Prewarmed 512-thread block-uniform `B == 16` `HeadScreen` (`qw4_head_screen_pass1_nvfp4_b16_v17`, bitwise identical; `+7.3–9.0 tok/s` `c=16` in raw `stator-bench`: `235.1 / 237.0` rep2 vs `228.2 / 228.0`).
  9. `HC_UP_V2` (`STATOR_NO_V17_HC_UP_V2`): `(col, stream)`-parallel `qw4_hc_up_mix_v2` folding `qw4_hc_lowrank_act` for `rows <= 4` (`REG:38/39 STACK:0 LOCAL:0`, bitwise identical; `92.0–92.2` vs `90.0` in raw `c=1` `stator-bench`).
- **Verification & Telemetry (`spark2` GB10, `fleetq #17768/#17777/#17780`):**
  - Build (`-DSTATOR_WERROR=ON`, `-j4`, CUDA `13.0`): `0` warnings; `./scripts/check_kernel_prefixes.sh`: OK.
  - `cuobjdump`: `0 TCGEN|UTMA` (`qw4_*.cu.o`), `0 .ftz` (`exact`/`screen`/`batch`), `STACK:0`/`LOCAL:0` on all kept `v0.17` kernels.
  - `ctest`: `22/22 PASS` (`78.47 s`, post-prune).
  - `compute-sanitizer`: `memcheck` `0` errors on all 5 property suites + 5 `test_qwen4_kernels` subsets (`fp8row_parity`, `hc`, `qsa_keys`, `chunk`, `moe`); `racecheck` `0` hazards on `prop_mtp_parity`, `prop_qwen4_prefill`, `prop_qwen4_kernels`, `prop_batch_longctx`, and `test_qwen4_nvfp4` (`prop_nvfp4_kernels` full `racecheck` >30m skipped in favor of `test_qwen4_nvfp4`).
  - Telemetry: `earlyoom` active, `MemAvailable = 37–38 GiB` during `stator-serve` (`--kv-budget-gb 14`), `2398–2405 MHz`, `45–62 °C`, `12.35–16.92 W` sampled.
  - `localeval` `unanimis` runs: `d26cc7f5` (`off`), `6e50be81` (`off-32k`), `3b2caa52` (`mtp`), `fd97795e` (`mtp-gsm8k50`).
- **Prior Baseline:** `v0.16.0` (`4,435` 4K prefill / `3,982` 32K prefill / `151.8–152.6` `c=16` / `96.0%` GSM8K-50 `115.3 s`).

## Reverted Losers (`v0.17.0`)
| Candidate | Result in Paired A-B-B-A / Live Eval | Disposition |
|---|---|---|
| `QSA_PIPE` | `0.0%` @ 32K, `-0.2%` @ 4K in paired prefill ablation | Pruned (`0782483`) |
| `GDN_TRI` | `+0.011` `KL21 long` drift (`0.1294` vs `0.1185`) for `<0.5%` gain | Pruned (`0782483`) |
| `B16_SINGLE_L128` | `-4.5%` `c=16` raw decode in paired ablation | Pruned (`0782483`) |
| `B16_N2` | `-7.2%` `c=16` raw decode (`REG:175`) | Pruned (`0782483`) |
| `GDN_CONV_GATES` | `-0.1%` `c=1`, `-0.7%` `c=16` in paired ablation | Pruned (`0782483`) |
| `MTP_ADAPT_K3` | Dropped `GSM8K-50` from **`0.980` (`49/50`, `102.5 s`)** to `0.920` (`46/50`, `103.4 s`) & slowed `126t` decode (`186.7` -> `114.9`) | Pruned (`5dd2692`) |

## Next Steps
- Investigate the HTTP server vs raw engine `c=4` (`125.9` vs ~`174`) and `c=16` (`163.1` vs `237.0`) batch scheduling/SSE overhead gap (`src/server/` + `qwen4_graph.cpp` `decode_batch`).
- Evaluate `DP=2` / `TP=2` ConnectX-7 RoCE scaling across `spark1` + `spark2`.
