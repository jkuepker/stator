# `STATE.md` — `stator`

## Current Focus
- **Active Milestone:** Phase 7 (`v0.7.0` — Fast MTP (`Verify` `HeadScreen` + NVFP4 Draft + Deferred `j=K` + `K=3`) + Vectorized GDN / `R=2..8` Verify + SMEM FP8 Quant + Opt-In SM121 `mxf4nvf4.block_scale`) COMPLETE & VERIFIED on `spark1` (`NVIDIA GB10 / sm_121a`, `121.69 GiB` unified LPDDR5X).
- **Next Major Phases:** Multi-Spark `TP=2` over ConnectX-7 RoCE (`spark1,spark2`) and `Inkling2` (`thinkingmachines/Inkling-2-Mini`) bring-up.

## Completed & Key Decisions
- **`v0.1.0` (`3aa80af`):** IEEE-strict eager FP8 MVP (`13/13 ctest`, 0 warnings, `4K prefill 116 tok/s`, `decode 11.5 tok/s`, `c=4 4.5 tok/s`).
- **`v0.2.0` (`1e24aa2`):** SM121 TC prefill + CUDA Graphs + HeadScreen + `mtp.layers.0` (`18/18 ctest`, `4K prefill 251 tok/s`, `96.0% GSM8K-25`). Diagnosed `977.81 s` NFS PLE bottleneck.
- **`v0.3.0` (`9b790cd`):** Pre-stacked calibrated NVFP4 + batched CUDA Graphs + `32K` + `--prefault-unwired` (`22/22 ctest`, PLE `0.23–0.36 s`, `4K prefill 335 tok/s`, `decode 29.5 tok/s`, `c=4 24.1 tok/s`, `33.8K 22.9 tok/s`, `92.0% GSM8K-25`).
- **`v0.4.0` (`f69dc8a`):** GB10 Roofline Kernels (`hc_read` TC, SMEM `qw4_moe_combine`, vectorized `qw4_gdn_chunk`, `BM=32`, prewarmed batched TC/MMA, 128B `qw4n_dot_rows_vec` + `qw4_bf16_gemv_smalln`, 16-warp `uint4` attention; `4K prefill 879 tok/s` / `1,197 marg`, `decode 33.8`, `c=4 39.9`, `c=16 24.8`, `GSM8K-25 = 0.920` / `118.6 s`).
- **`v0.5.0` (`28390ee`):** SM121 native FP4/FP8 PTX (`cvt.rn.f16x2.{e2m1x2,e4m3x2}`), `R=1` decode kernels (`256.7 GB/s`), adaptive `BM=16/32/64`, batched `HeadScreen`, `c=16` sampler fix + burst admission (`4K prefill 1,009 tok/s` / `1,396 marg`, `124t decode 36.9 off / 39.5 mtp`, `c=4 51.6`, `c=16 61.0`, `GSM8K-25 = 0.920` / `98.5 s`).
- **`v0.6.0` (`e180dcf`):** `FP8_PerRow` dense repack (`weight_tier=2`, `1.52 GiB` saved), `cuBLASLt` `213 TFLOPS` FP8 prefill, grouped-GEMV `c=16` MoE + 256-thread `BM=32`, vectorized `float2`/`uint4` GDN/KV/RMSNorm (`--spec off`: `124t 53.4 tok/s`, `c=4 57.8`, `c=16 73.9`, `32K 48.6`; `GSM8K-25 = 0.960` / `76.2 s`).
- **`v0.7.0` (Fast MTP + Verify Vectorization + Opt-In SM121 `mxf4nvf4` MMA):**
  - **Fast MTP (`qwen4_graph.cpp`, `qw4_head_screen.cu`, `qw4_mtp_opt.{hpp,cpp}`):** Enabled lossless batched `qw4_head_screen_batch` + fused `dispatch_mtp_verdict_greedy` inside the `Mode::Verify` CUDA Graph (`STATOR_NO_V07_VERIFY_HEADSCREEN=1` rollback), added GPU-built NVFP4 (`~286 MB`) single-pass `qw4_head_screen_draft_nvfp4` for `Mode::MtpDraft` (`STATOR_NO_V07_NVFP4_DRAFT_HEAD=1`), deferred trailing `j=K` MTP completion row strictly to `accepted == K` (`STATOR_NO_V07_MTP_DEFER_TAIL=1`), and tuned `kDefaultMtpK = 3`.
  - **GDN / Verify Vectorization (`qw4_gdn_exact.cu`, `qw4_nvfp4_exact.cu`, `qw4_bf16_gemv_exact.cu`, `qw4_fp8row_exact.cu`):** Vectorized `qw4_gdn_recurrent`/`replay` (`float2` `__ldcs`/`__stcs`, `0` spills), upgraded `R=2..8` verify NVFP4 MoE, BF16 GEMV, and FP8 GEMV (`256` threads, SMEM `sx` caching, SM121 PTX, `0`-bit `R=1 == R=2..8` parity).
  - **FP8 Prefill & Opt-In SM121 `mxf4nvf4.block_scale` (`qw4_fp8row_mma.cu`, `qw4_nvfp4_mma.cu`, `qw4_nvfp4_dispatch.{hpp,cpp}`):** Single-read 16 KiB SMEM `qw4_bf16_to_fp8_row` (`__frcp_rn(scale)` + 16B `uint4` stores) + `prequantized_x` sibling reuse across GDN (`qkv+z`) and Attn (`q+k+v+idx_qk`) in `qwen4_graph.cpp`; implemented `OUTER_VEC_32F` BF16 direct path (confirmed `sm_121a` cuBLAS 13.1.1 returns `NOT_SUPPORTED`, cleanly cached/falls back); verified SM121 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`0`-ULP oracle `P9`, Qwen4 `D=2048` FP64 `P10`, `133` `OMMA`/`QMMA`, `0` `TCGEN|UTMA`). Made `mxf4nvf4` **opt-in via `STATOR_V07_HW_FP4_MMA=1`** after A/B `KL21` + `GSM8K-50` showed default W4A16 BF16 delivers cleaner `KL21` (`0.146047 / 0.050749`, `0/159` conf misses) and `GSM8K-50` (`0.900` vs `0.880`) vs `+1.7%` `4K` prefill (`1,022` vs `1,005`).
  - **Build & Tests (`spark1`):** Release `-DSTATOR_WERROR=ON` (`-j4`, `sm_121a`, CUDA `13.0.88`): **0 warnings**, **`22/22` `ctest` PASS (`49.72 s`)**, `check_kernel_prefixes.sh` OK, `0` `TCGEN|UTMA`, `133` `OMMA|QMMA`.
  - **Verification (`qwen4-35b-a3b-nvfp4-fp8d.stator`, default W4A16 BF16):** Short `KL21 = 0.146047`, Long `KL21 = 0.050749` (`0/159` conf misses, `nonfinite = 0`), live `T=0` `spec_off == spec_mtp` `0`-diff on short (`96/96`) & long (`228 -> 128`), `GSM8K-50 = 0.900` (`45/50`, `23/25` 2nd half, `76.4 tok/s`, `6d66ccc6`; opt-in `HW_FP4=ON`: `0.880` / `52.6 s` `GSM8K-25`, `411c3e92`).
  - **`localeval` (`spark1`, `2398–2411 MHz`, `11.15–12.98 W`, `44–57 °C`, `83–85 GiB` free RAM, PLE `0.120–0.334 s`):**
    - `--spec mtp` (`df89b48a`): `123t` `300 tok/s` / **`67.3` dec (`92.1` peak, `102.7` max)** (`+48.2%` vs `v0.6.0`), `1004t` `850` (`1,141` marg) / **`65.4` dec (`99.0` peak, `113.5` max)**, `4099t` `913` (`935` marg) / **`57.2` dec (`83.5` peak, `103.2` max)**, `c=4` **`40.3 tok/s`**, `47.9%` MTP accept (`932/1944`).
    - `--spec off` (`714e37d4`, `c9c90f4e`, `1c0f3ef2`): `124t` `308` / `53.0` dec, `1002t` `880` (`1,195` marg) / `51.9` dec, `4099t` `946` (`969` marg) / `48.8` dec, `c=4` `57.2`, **`c=16` `74.6`**, `33.9K` `777` prefill / `48.2` dec.

## Open Questions / Blockers
- Single-stream `--spec mtp` (`67.3 tok/s`, `99.0–113.5` burst) now cleanly beats `--spec off` (`53.0 tok/s`) across `128 / 1K / 4K` contexts by `+17%` to `+27%` while retaining `0`-bit `T=0` parity. Multi-Spark `TP=2` over ConnectX-7 RoCE (`spark1,spark2`) and `Inkling2` are next.

## Next Steps
1. Implement `TP=2` RoCE all-reduce path across `spark1,spark2` (`fleetq --host spark1,spark2 --each`).
2. Bring up `Inkling2` (`thinkingmachines/Inkling-2-Mini`) reusing `stator` core (`KL21`, `DFlash2`/`DSpark`, `NVFP4`).
