# `STATE.md` — `stator`

## Current Focus
- **Active Milestone:** Phase 4 (`v0.4.0` — GB10 Roofline Push) COMPLETE & VERIFIED on `spark1` (`NVIDIA GB10 / sm_121a`, `121.69 GiB` unified LPDDR5X).
- **Next Major Phases:** Multi-Spark `TP=2` over ConnectX-7 RoCE (`spark1,spark2`) and `Inkling2` (`thinkingmachines/Inkling-2-Mini`) bring-up.

## Completed & Key Decisions
- **`v0.1.0` (`3aa80af`):** IEEE-strict eager FP8 MVP (`13/13 ctest`, 0 warnings, `4K prefill 116 tok/s`, `decode 11.5 tok/s`, `c=4 4.5 tok/s`).
- **`v0.2.0` (`1e24aa2`):** SM121 TC prefill + CUDA Graphs + HeadScreen + `mtp.layers.0` (`18/18 ctest`, `4K prefill 251 tok/s`, `96.0% GSM8K-25`). Diagnosed `977.81 s` NFS PLE bottleneck.
- **`v0.3.0` (`9b790cd`):** Pre-stacked calibrated NVFP4 + batched CUDA Graphs + `32K` + `--prefault-unwired` (`22/22 ctest`, PLE `0.23–0.36 s`, `4K prefill 335 tok/s`, `decode 29.5 tok/s`, `c=4 24.1 tok/s`, `33.8K 22.9 tok/s`, `92.0% GSM8K-25`).
- **`v0.4.0` (GB10 Roofline Kernels + `hc_read` TC + Prewarmed Batched TC/MMA + `BM=32`):**
  - **Root-Cause Kernels Crushed (`nsys` 1024+16 total kernel time `8.19 s -> 2.01 s`, `4.07x` faster):**
    - Wired `hc_read` `allow_tc` (`W_down`/`W_up` via `cuBLASLt` instead of 101k `qw4_bf16_gemv` chunked calls): `qw4_bf16_gemv` GPU time down **36×** (`4,103 ms -> 10.3 + 102.8 ms`).
    - Shared-memory insertion sort in `qw4_moe_combine`: **12.7×** faster (`715 ms -> 56.2 ms`).
    - Precomputed `tg_beta_exp_gamma` + `uint2`/`float4` SMEM-tiled `qw4_gdn_chunk_prep` / `qw4_gdn_chunk_scan` (with `sm_121a` ITS `__syncwarp()` fix): **3.84× / 4.76×** faster.
    - `BM = 32` specialization in `qw4_nvfp4_mma.cu` + prewarmed `cuBLASLt` + `nvfp4_moe_mma` captured inside `Qwen4BatchDecodeRunner` (`0` rollbacks).
    - 8-warp cooperative `qw4_bf16_gemv_smalln`, 128B coalesced `qw4n_dot_rows_vec` + LUT (`K % 256 == 0`), and 16-warp `uint4` `qw4_attn_decode_ctrl_vec256` / 8-warp `qw4_batch_attn_decode_vec256` (`head_dim = 256`).
  - **Build & Tests:** Release `-DSTATOR_WERROR=ON` (`-j4`, `sm_121a`, CUDA `13.0.88`): **0 warnings**, **22/22 `ctest` PASS (`29.78 s`)**, **451 passed / 7 skipped `pytest`**, `check_kernel_prefixes.sh` OK, 0 `ULEA` pointer truncation in SASS.
  - **Verification (`Qwen4-35B-A3B-NVFP4`):** Short `KL21 = 0.148367` (**`top1 = 86.23%`**, `nonfinite = 0`), Long **`KL21 = 0.049083`** (`top1 = 86.98%`, `nonfinite = 0`); live `T=0` `spec_off == spec_mtp` 0-diff match.
  - **`localeval` (`spark1`, `2411 MHz`, `12.85–13.51 W`, `56–60 °C`, `82–84 GiB` free RAM, PLE gather `0.21–0.36 s`):**
    - `--spec off`: `124t` **`241 tok/s`** (`0.51 s TTFT`) / `31.0` dec, `999t` **`804 tok/s`** (**`1,197` marg**) / `30.7` dec, `4101t` **`879 tok/s`** (`906` marg, `4.67 s TTFT`) / `29.5` dec, `c=4` **`39.9 tok/s`** (**8.87×** `v0.1.0`), `c=16` **`24.8 tok/s`**, `33.8K` **`732 tok/s`** prefill / **`28.6 tok/s`** decode (`cd471754`, `56080e8b`, `ad430316`).
    - `--spec mtp`: `125t` **`32.7 dec`** (`46.2` peak), `1002t` **`781`** (`1,158` marg) / **`33.8` dec** (`45.4` peak, **`51.8`** max), `4100t` **`855`** / **`31.7` dec** (`43.9` peak), `c=4` `25.6 tok/s`, **`GSM8K-25 = 0.920` (`23/25`, `118.6 s` wall = `6.84x` faster vs `v0.2.0`, `36.5` inc. dec, `45.2%` MTP accept)** (`605d4158`, `af4e34f3`).

## Open Questions / Blockers
- Decode bandwidth `c=1` (`~30–34 tok/s`) and prefill (`879–1,197 tok/s`) are now squarely limited by GB10 hardware DRAM / BF16+FP4 compute; next 2× leap comes from `TP=2` across `spark1,spark2` over ConnectX-7 RoCE (`4` HCAs detected).

## Next Steps
1. Implement `TP=2` NCCL/RoCE ring all-reduce path across `spark1,spark2` (`fleetq --host spark1,spark2 --each`).
2. Bring up `Inkling2` (`thinkingmachines/Inkling-2-Mini`) reusing `stator` core (`KL21`, `DFlash2`/`DSpark`, `NVFP4`).
