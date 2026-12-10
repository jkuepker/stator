# `stator` — Working State

**Updated:** 2026-12-10 (v0.18.0 shipped on `spark2` GB10)

## Current Focus
- **`v0.18.0` shipped & verified** on `main` (tag `v0.18.0`): 9 `c=1` decode & MTP optimizations kept behind live `STATOR_NO_V18_*` rollback flags, 3 losing/regressive candidates (`HEAD_2BIT`, `MOE_COMBINE_DECODE`, `SUFFIX_CASCADE`) pruned cleanly via paired `A-B-B-A` + live `localeval` + `GSM8K-50`.
- **Headline `v0.18.0` live `localeval` (`spark2` GB10, `thinking=off`, `--spec off` / `--spec mtp`):**
  - **Decode (`c=1` `--spec mtp`):** `124t` **`126.0 tok/s`** (`126.9` srv, **`+15.6%`** srv, `198.2` peak), `1K` **`123.7 tok/s`** (`183.6` peak), `4K` **`116.2 tok/s`** (`117.1` srv, **`+8.1%`**, `174.8` peak), `32K` (`33,891t`) **`115.0 tok/s`** (`108.8` srv, `177.2` peak).
  - **Decode (`c=1` `--spec off`):** `126t` **`103.7 tok/s`** (`93.1` srv, `151.9` peak), `1K` `91.0` (`91.7` srv), `4K` **`86.6 tok/s`** (`87.4` srv, **`+8.3%`**), `32K` (`33,866t`) **`87.8 tok/s`** (`84.7` srv, **`+11.1%` cli / `+6.5%` srv**).
  - **Prefill (`--spec off`):** `126t` `677 tok/s` (`0.19 s`), `1K` `2,591 tok/s` (`0.39 s`, `4,363` marg), `4K` **`4,942 tok/s`** (`5,019` srv, `0.83 s`, **`7,004` marg**), `32K` **`4,759 tok/s`** (`7.12 s` TTFT).
  - **Batch (`--spec off`):** `c=4` **`127.7 tok/s`**, `c=16` `160.3 tok/s` (raw `stator-bench` `c=16`: `198.0–198.4` vs `195.5`).
  - **Accuracy & Parity:** **`GSM8K-50` = `0.980` (`49/50`, `98.3 s` wall, `159.2` inc. dec — `-4.6 s` & `+9.7 tok/s` vs `v0.17.0`, `0` errors, `72.7%` accept `9,365/12,874`)**; **`KL21` `short 0.207363` (`0.232107` autotuned `tool_use`) / `long 0.118485–0.123325`** (`0` nonfinite); **`T=0` `off == mtp` `Stage 2 c=1` `4/4` & `Stage 3` (`STATOR_NO_V08_MTP_AUTO_BATCH=1`) `c=1` `4/4` & `c=4` `4/4` vs `off c=1`**.

## Completed & Key Decisions (`v0.18.0`)
- **Kept Optimizations (`9`, each behind live `STATOR_NO_V18_*=1` rollback):**
  1. `QSA_SCORE_MULTI` (`STATOR_NO_V18_QSA_SCORE_MULTI`): `qw4_qsa_score_multi_ctrl` 32-group SMEM tile scored across `R` rows (`REG:53 STACK:0`; `+3.8%` `off 4096`).
  2. `QSA_ATTN_V2` (`STATOR_NO_V18_QSA_ATTN_V2`): `qw4_attn_decode_ctrl_v2` `H_cta=2` GQA + 2-stage `cp.async.cg` SMEM ring (`STACK:0`; `+2.5%` `off 4096`; combined QSA wins `+6.7%` `off 4096` and `+15–17 tok/s` `mtp 4096`).
  3. `NVFP4_GEMV_V2` (`STATOR_NO_V18_NVFP4_GEMV_V2`): `qw4_nvfp4_gemv_v18<1..4>` (`__shfl_down_sync` `L<=32`, 4B scale superpass, `REG:95..128 STACK:0 LOCAL:0`).
  4. `MOE_EXACT_V2` (`STATOR_NO_V18_MOE_EXACT_V2`): `qw4_nvfp4_moe_{gate_up,down}_v18<1..4>` (`REG:92..128 STACK:0 LOCAL:0`; combined with `NVFP4_GEMV_V2` gives `+2.8–7.0 tok/s` in `mtp` `211.9` vs `204.9`).
  5. `MTP_ADAPT_K3` (`STATOR_NO_V18_MTP_ADAPT_K3`): Per-request `AdaptiveK3Tracker` (`K=2<->3` per-request Q16 EWMA isolated across concurrency; verified `0.980` GSM8K-50 & `0` cross-request drift in `prop_mtp_parity --gpu` `== 11 ==`).
  6. `MTP_CHAIN_GRAPH` (`STATOR_NO_V18_MTP_CHAIN_GRAPH`): `encode_mtp_chain_graph` + `qw4_mtp_chain_ctrl` (`REG:40 STACK:0`) single-graph draft chain for `K=1..7`.
  7. `HC_UP_V3` (`STATOR_NO_V18_HC_UP_V3`): `uint4` staging on Po2 `rank >= 8` in `qw4_hc_up_mix_v2` (`STACK:0`).
  8. `GDN_REC_V2` (`STATOR_NO_V18_GDN_REC_V2`): Fused `khat`/`qhat` L2 reductions in `qw4_gdn_recurrent<8, true>` (`REG:64 STACK:0`).
  9. `BF16_GEMV_V2` (`STATOR_NO_V18_BF16_GEMV_V2`): `kParRed` parallel reduction across `qw4_bf16_gemv_{smalln,pair}` (`REG:37..56 STACK:0`; combined GDN/HC/BF16 wins `+2.1–3.3 tok/s` `mtp` and `+2.7` `c=16`).
- **Verification & Telemetry (`spark2` GB10, `fleetq #17872/#17888/#17932`):**
  - Build (`-DSTATOR_WERROR=ON`, `-j4`, CUDA `13.0.88`): `0` warnings; `./scripts/check_kernel_prefixes.sh`: OK; `0 TCGEN|UTMA`, `0 .ftz`, `STACK:0`/`LOCAL:0` on all kept `v0.18` kernels.
  - `ctest`: `22/22 PASS` (`85.65 s` post-prune). Real-bundle `prop_mtp_parity --gpu`: `== 11 ==` all `20/20 PASS` (`== 5 ==` has 4 pre-existing `spec-off c=4` batch-vs-`c=1` diffs reproduced identically with all `v0.18` flags `=1`).
  - `compute-sanitizer`: `memcheck` `0` errors across all 5 property suites (`prop_nvfp4_kernels` `trials=1` `1,017/1,017`) + `test_qwen4_kernels` (`decode_tail_v18`, `fp8row_parity`) + `test_qwen4_nvfp4`; `racecheck` `0` hazards across `prop_mtp_parity` (`45/45` final), `prop_qwen4_prefill` (`592/592`), `prop_qwen4_kernels` (`103/103`), `prop_batch_longctx`, `test_qwen4_nvfp4` (`323/323`), and `test_qwen4_kernels decode_tail_v18` (`24/24`).
  - Telemetry: `earlyoom` active, `MemAvailable = 36–38 GiB` during `stator-serve` (`--kv-budget-gb 14`), `2398–2405 MHz`, `47–64 °C`, `13.74–16.05 W`.
  - `localeval` `unanimis` runs: `51b7b414` (`off`), `fed7d45f` (`off-32k`), `79820bc0` (`mtp-final`), `103eb797` (`mtp-32k-final`), `edccb783` (`mtp-gsm8k50-final`).
- **Prior Baseline:** `v0.17.0` (`85819c1`).

## Reverted Losers (`v0.18.0`)
| Candidate | Result in Paired A-B-B-A / Live Eval | Disposition |
|---|---|---|
| `HEAD_2BIT` | Slowed `off 128` (`89.9` vs `91.8`), `off 4096` (`81.15` vs `85.6`, `-4.5 tok/s`), `mtp 4096` (`189` vs `211`), drifted `KL21 short` (`0.2331` vs `0.2074`), +`149 MB` | Pruned (`2bc3eb7`) |
| `MOE_COMBINE_DECODE` | Slower across `off 4096` (`85.6` vs `85.9`), `mtp 128` (`142.4/160.2` vs `160.7`), and `c=16` (`194.7` vs `198.2`) | Pruned (`2bc3eb7`) |
| `SUFFIX_CASCADE` | Only `23.0%` live acceptance (`257/1118`) and slower `GSM8K-50` (`154.4` vs `159.9`) & `4K` (`185.5` vs `192.5`) | Pruned (`5b5f446`) |

## Next Steps
- Investigate why batched `--spec off c=4` diverges from `c=1` on real 35B weights (`prop_mtp_parity --gpu` `== 5 ==`) and close the `c=4`/`c=16` HTTP vs raw gap (`160.3` vs `198.2`).
- Evaluate `DP=2` / `TP=2` ConnectX-7 RoCE scaling across `spark1` + `spark2`.
