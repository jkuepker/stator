# `stator` — Working State

**Updated:** 2026-12-10 (`v0.19.0` shipped on `spark2` GB10)

## Current Focus
- **`v0.19.0` shipped & verified** on `main` (tag `v0.19.0`): 5 optimizations kept behind live `STATOR_NO_V19_*` rollback flags (`c=1` speculative `R=5/6` `v18` exact kernels, confidence-adaptive `K<=5`, fast top-2 draft head, plus prefill `CHUNK8192` and `0`-bit exact `FP8_EPILOGUE_V2`), while 3 tested alternatives (`NF3_G32`, `QSA_UNION_BR4`, `MOE_FP4_MMA` `kTerms=2`/`kTerms=3`) were cleanly pruned by paired `A-B-B-A` + `KL21` gates.
- **Headline `v0.19.0` live `localeval` & raw `stator-bench` (`spark2` GB10, `thinking=off`):**
  - **Decode (`c=1` `--spec mtp`):** `124t` **`169.6 tok/s`** (`+34.6%` vs `v0.18` `126.0`, `261.2` peak / `281.8` max), `1K` **`133.6 tok/s`** (`+8.0%`, `172.6` peak), `4K` `113.8 tok/s` (`470.4` max peak), `32K` (`33,915t`) `113.8 tok/s` (`236.3` rep1, `381.0` max peak).
  - **Raw `stator-bench` `c=1` MTP (`4,096` ctx, `gen=256`):** **`231.8 / 239.9 tok/s`** (`eff=5.15–5.31`, **`+12.5%`** vs `v0.18` `207.3 / 213.3`); fixed `K=4` **`+20.8%`** (`196.0 / 212.8` vs `161.5 / 176.2`), fixed `K=5` **`+35.1%`** (`230.7 / 221.9` vs `170.8 / 166.3`).
  - **Decode (`c=1` `--spec off`):** `126t` `92.1 tok/s` (`92.9` srv), `1K` `89.8 tok/s` (`90.5` srv), `4K` `85.8 tok/s` (`86.5` srv), `32K` (`33,892t`) `83.4 tok/s` (`83.9` srv).
  - **Prefill (`--spec off`):** `126t` `686 tok/s` (`0.18 s`), `1K` **`3,010 tok/s`** (`+16.2%`, `0.33 s`, `5,853` marg), `4K` `4,629 tok/s` (`4,988` rep3; raw `stator-bench` **`5,153–5,187 tok/s`** vs `5,108–5,132`), `32K` (`33,892t`) **`4,811 tok/s`** (`4,863` max, `7.04 s` TTFT; raw `stator-bench` **`4,849–4,931 tok/s`**).
  - **Batch (`--spec off` / `--spec mtp`):** `c=4` **`129.4`** / **`125.4 tok/s`** (`+1.3%` / `+4.8%`), `c=16` `159.1` / `154.2 tok/s`.
  - **Accuracy & Parity:** **`GSM8K-50` = `0.980` (`49/50`, `99.0 s` wall, `158.2` inc. dec, `0` errors)**; **`KL21` `short 0.207363` / `long 0.118485`** (`0` nonfinite); **Live `T=0` HTTP `off == mtp`: `4/4`**.

## Completed & Key Decisions (`v0.19.0`)
- **Kept Optimizations (`5`, each behind live `STATOR_NO_V19_*=1` rollback):**
  1. `R56_V18_EXACT` (`STATOR_NO_V19_R56_V18_EXACT`): Extended `qw4_nvfp4_gemv_v18<5|6>` and fused `qw4_nvfp4_moe_{gate_up,down}_v18<5|6>` (`__shared__` base/epilogue metadata + half-quarter `dq4` eliminating all stack spills: `REG:127–128 STACK:0 LOCAL:0`) so `K=4,5` (`R=5,6`) verify never falls back to `v16<8>`.
  2. `MTP_CONF_DEPTH` (`STATOR_NO_V19_MTP_CONF_DEPTH`): Per-request confidence-adaptive `AdaptiveConfMtpController` (`qwen4_mtp_opt.{hpp,cpp}`) scaling speculative depth dynamically up to `K <= 5` (`R <= 6`) based on draft runner-up probability margin & accept rate.
  3. `MTP_DRAFT_FAST` (`STATOR_NO_V19_MTP_DRAFT_FAST`): Fit-grid top-2 margin head (`qw4_head_screen.cu`) + streamlined single-graph MTP chain (`qwen4_graph.cpp`).
  4. `CHUNK8192` (`STATOR_NO_V19_CHUNK8192`): Doubled `kMaxPassRows` from `4096` to `8192` (`qwen4_constants.hpp`, `qwen4_backend.cpp`, `qwen4_graph.cpp`, `main_bench.cpp`), halving `32K` weight reloads from `8 -> 4` passes at `~1 GiB` extra scratch (`79 GiB` raw / `36 GiB` live free).
  5. `FP8_EPILOGUE_V2` (`STATOR_NO_V19_FP8_EPILOGUE_V2`): `0`-bit exact specialized `hc_count==4` epilogue (`qw4_fp8row_mma.cu`) and `qw4_moe_combine_vec8_v2` (`qw4_fp8b128_moe_exact.cu`, `REG:80 STACK:0 LOCAL:0`), verified bit-identical to v0.18 in `prop_nvfp4_kernels` P20d/P20e.
- **Verification & Telemetry (`spark2` GB10):**
  - Build (`-DSTATOR_WERROR=ON`, `-j4`, CUDA `13.0.88`): `0` warnings; `./scripts/check_kernel_prefixes.sh`: OK.
  - `ctest`: `22/22 PASS` post-merge (`100%`). Real-bundle `prop_mtp_parity --gpu`: `18/18` `== 14 ==` (`v0.19`) checks and `20/20` `== 11 ==` (`v0.18`) checks pass (`114/118` total; same 4 pre-existing `== 5 ==` `--spec off c=4` batch diffs from `v0.18.0`).
  - `compute-sanitizer`: `memcheck` `0` errors across `prop_mtp_parity` (`68/68`), `prop_nvfp4_kernels --trials 1` (`1,332/1,332`), `prop_qwen4_prefill`, and `prop_batch_longctx`; `racecheck` `0` hazards across `prop_mtp_parity`, `prop_nvfp4_kernels --trials 1` (Phase 1 `1,096/1,096`), `prop_qwen4_prefill` (`695/695`), `test_qwen4_prefill_mma`, `test_qwen4_kernels`, and `test_qwen4_nvfp4`.
  - Telemetry: `earlyoom` active, `MemAvailable = 36 GiB` (`stator-serve` `--kv-budget-gb 14`) / `79 GiB` (`stator-bench`), `2398–2405 MHz`, `45–62 °C`, `12.2–38.7 W`.
  - `localeval` `unanimis` runs: `8713d06e` (`v19-final-off`), `3db9aaec` (`v19-final-mtp`), `7bbe2da5` (`v19-final-mtp-gsm8k50`).
- **Prior Baseline:** `v0.18.0` (`6e74db6`).

## Rejected / Reverted Experiments (`v0.19.0`)
| Candidate | Result in Paired A-B-B-A / Quality Gate | Disposition |
|---|---|---|
| `NF3_G32` (`3.25 bpw` 3-bit expert quant) | `KL21 short` drifted `+44%` (`0.2994` vs `0.2074`), decode slower than `NVFP4_G16` (`81.2–84.1` vs `86.7–86.8` off; `194.1–206.1` vs `207.3–213.3` mtp) because scalar 3-bit funnel-shift unpack loses to `SM121` hardware `cvt.rn.f16x2.e2m1x2` + `uint4` loads | Rejected & removed (worktree + temp bundle) |
| `QSA_UNION_BR4` (`4`-row sparse union QSA prefill) | `racecheck`-clean (`695/695`), flat at 4K (`5,054–5,103` vs `5,075–5,092`), **`-5.8%` slower at 32K** (`4,546–4,581` vs `4,821–4,859 tok/s` for `BR=2`) due to larger union key sets, halved `TcBc=32` tile, and `REG:120/121` (vs `BR=2` `REG:68/85`) | Pruned (worktree removed) |
| `MOE_FP4_MMA` (`kTerms=2` / `kTerms=3` `cp.async.cg` default-ON) | `kTerms=2` + `FP8_EPILOGUE_V2` hit `5,151–5,174` (4K) / `4,872–4,919` (32K) but **`KL21 short = 0.228714`** failed `<= 0.215` gate; `kTerms=3` passed `KL21` (`0.2041`) but was flat/slower than `W4A8 + EPILOGUE_V2` (`5,101–5,115` vs `5,138–5,154`; `4,839–4,841` vs `4,851–4,867`) | Pruned from `qw4_nvfp4_*` before merge |

## Next Steps
- **Remaining Prefill Headroom (`32K` ~`4.8K–4.9K` vs `213 TFLOPS` FP8 / `273 GB/s` DRAM):** Attack `GDN` prefill (`14.9%` of 32K `nsys`: `chunk_prep_bf16_tc` + `chunk_scan_bf16_tc`) and `hc_norm_quant_inj` + `bf16_to_fp8_row_reg` fusion (`5.1%`).
- **Remaining `c=1` Headroom:** Investigate why `c=1` MTP acceptance on high-entropy prompts limits `localeval` 1K–32K (`114–134 tok/s`) vs structured code/reasoning (`231–240 tok/s` raw, `470 tok/s` burst), plus fix the pre-existing `spec-off c=4` batch-vs-`c=1` divergence (`prop_mtp_parity --gpu` `== 5 ==`) and scale across 2× DGX Spark (`TP=2` / `DP=2` over ConnectX-7 RoCE).
