# `STATE.md` — `stator`

## Current Focus
- **Active Milestone:** Phase 5 (`v0.5.0` — SM121 Native FP4/FP8 PTX + Roofline Decode & True `c=16` Batching) COMPLETE & VERIFIED on `spark1` (`NVIDIA GB10 / sm_121a`, `121.69 GiB` unified LPDDR5X).
- **Next Major Phases:** Multi-Spark `TP=2` over ConnectX-7 RoCE (`spark1,spark2`) and `Inkling2` (`thinkingmachines/Inkling-2-Mini`) bring-up.

## Completed & Key Decisions
- **`v0.1.0` (`3aa80af`):** IEEE-strict eager FP8 MVP (`13/13 ctest`, 0 warnings, `4K prefill 116 tok/s`, `decode 11.5 tok/s`, `c=4 4.5 tok/s`).
- **`v0.2.0` (`1e24aa2`):** SM121 TC prefill + CUDA Graphs + HeadScreen + `mtp.layers.0` (`18/18 ctest`, `4K prefill 251 tok/s`, `96.0% GSM8K-25`). Diagnosed `977.81 s` NFS PLE bottleneck.
- **`v0.3.0` (`9b790cd`):** Pre-stacked calibrated NVFP4 + batched CUDA Graphs + `32K` + `--prefault-unwired` (`22/22 ctest`, PLE `0.23–0.36 s`, `4K prefill 335 tok/s`, `decode 29.5 tok/s`, `c=4 24.1 tok/s`, `33.8K 22.9 tok/s`, `92.0% GSM8K-25`).
- **`v0.4.0` (`f69dc8a`):** GB10 Roofline Kernels (`hc_read` TC, SMEM `qw4_moe_combine`, vectorized `qw4_gdn_chunk`, `BM=32`, prewarmed batched TC/MMA, 128B `qw4n_dot_rows_vec` + `qw4_bf16_gemv_smalln`, 16-warp `uint4` attention; `4K prefill 879 tok/s` / `1,197 marg`, `decode 33.8`, `c=4 39.9`, `c=16 24.8`, `GSM8K-25 = 0.920` / `118.6 s`).
- **`v0.5.0` (SM121 Native FP4/FP8 PTX + `R=1` Decode + `c=16` Batch + Batched HeadScreen):**
  - **Root Fixes & Property Tests:** Fixed `st_validate_sampler` greedy `rows` cap (`[1, 65535]` without feedback; `[1, 8]` for Mode B / feedback) fixing simultaneous `c=16` `decode_batch`, and fixed concurrent `stator-bench` `cancel_flag` drain deadlock; added `test_greedy_batch_property` (`rows = 1..32`) and `test_bucket16_greedy_sampler_graph` (`B = 9, 12, 16`).
  - **SM121 Hardware FP4/FP8 PTX & MMA (`qw4_nvfp4_mma.cu`):** SWAR `-0` scrub + `cvt.rn.f16x2.{e2m1x2,e4m3x2}` (`F2FP.F16.E4M3.UNPACK_B` / `F2FP.F16.E2M1.UNPACK_B` / `HMUL2` in SASS, 0 `tcgen05`/TMEM), `BK=64` coalesced `uint4` loads + `uint16_t` scale pairs, adaptive `BM = 16 / 32 / 64` single-launch workspace sizing; exhaustive 4,096-pair dequant & adaptive-`BM` property tests (`P6–P7`).
  - **`R=1` Decode Kernels (`qw4_nvfp4_exact.cu`, `qw4_bf16_gemv_exact.cu`):** Removed `__constant__` bank serialization in `qw4n_dot_rows_vec`, specialized `R=1` fused `gate+up` / `down` / `gemv` with cooperative `__shared__` `x` caching and `test_r1_parity` 0-bit G0 verification (`256.7 GB/s` BF16 `in_proj_qkv`, `203–208 GB/s` routed NVFP4 MoE vs `~64 GB/s`).
  - **Batched `HeadScreen` + Burst Admission:** Vectorized `uint4` + `e4m3x2` `pass1`, added GPU-graph-capturable `qw4_head_screen_batch` (`bucket = 2/4/8/16`, `test_batch_headscreen_exact_and_graph`), enabled burst multi-request admission in `worker_loop`.
  - **Build & Tests (`spark1`):** Release `-DSTATOR_WERROR=ON` (`-j4`, `sm_121a`, CUDA `13.0.88`): **0 warnings**, **22/22 `ctest` PASS (`32.31 s`)**, **451 passed / 7 skipped `pytest`**, `check_kernel_prefixes.sh` OK, `0` `ULEA` truncations & `0` `tcgen05`/TMEM in `libstator_model_qwen4.a`.
  - **Verification (`Qwen4-35B-A3B-NVFP4`):** Short `KL21 = 0.148367` (`top1 = 86.23%`, `nonfinite = 0`), Long `KL21 = 0.049083` (`top1 = 86.98%`, `nonfinite = 0`); live `T=0` `spec_off == spec_mtp` 0-diff match (`92/92`).
  - **`localeval` (`spark1`, `2392–2411 MHz`, `11.86–13.33 W`, `42–60 °C`, `82–84 GiB` free RAM, PLE gather `0.20–0.36 s`):**
    - `--spec off` (`5b9d5160`, `a5db06bf`, `b8939120`): `124t` **`298 tok/s`** (`0.42 s TTFT`) / **`36.9`** dec (`39.9` peak), `1001t` **`958 tok/s`** (**`1,396` marg**) / **`36.4`** dec, `4099t` **`1,009 tok/s`** (**`1,026` marg**, `4.06 s TTFT`) / **`34.8`** dec, `c=4` **`51.6 tok/s`** (**11.47×** `v0.1.0`), `c=16` **`61.0 tok/s`** (**2.46×** `v0.4.0`), `33.9K` **`818 tok/s`** prefill / **`34.4` tok/s** decode.
    - `--spec mtp` (`9b4da96f`, `c768ee01`): `124t` **`39.5 dec`** (`58.3` peak, `64.3` max), `1002t` **`945`** (`1,380` marg) / `36.8` dec (`55.0` peak), `4099t` **`985`** / **`36.6` dec** (`64.0` max), `c=4` `30.7 tok/s`, **`GSM8K-25 = 0.920` (`23/25`, `98.5 s` wall = `8.24x` faster vs `v0.2.0`, `44.1` inc. dec, `45.1%` MTP accept)**.

## Open Questions / Blockers
- Decode bandwidth on GB10 (`256.7 GB/s` single-kernel BF16 GEMV vs ~273 GB/s theoretical LPDDR5X) and `4K` prefill (`1,009 tok/s`, `1,396` marginal) are now approaching 1× GB10 hardware physical limits; next 2× leap comes from `TP=2` across `spark1,spark2` over ConnectX-7 RoCE (`4` HCAs) or `Inkling2`.

## Next Steps
1. Implement `TP=2` RoCE all-reduce path across `spark1,spark2` (`fleetq --host spark1,spark2 --each`).
2. Bring up `Inkling2` (`thinkingmachines/Inkling-2-Mini`) reusing `stator` core (`KL21`, `DFlash2`/`DSpark`, `NVFP4`).
