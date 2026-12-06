# `STATE.md` — `stator`

## Current Focus
- **Active Milestone:** Phase 3 (`v0.3.0`) COMPLETE & VERIFIED on `spark1` (`NVIDIA GB10 / sm_121a`, `121.69 GiB` unified LPDDR5X).
- **Next Major Phases:** Multi-Spark `TP=2` over ConnectX-7 RoCE (`spark1,spark2`) and `Inkling2` (`thinkingmachines/Inkling-2-Mini`) bring-up.

## Completed & Key Decisions
- **`v0.1.0` (`3aa80af`):** IEEE-strict eager FP8 MVP (`13/13 ctest`, 0 warnings, `KL21 = 0.0750 / 0.0195`, `4K prefill 116 tok/s`, `decode 11.5 tok/s`, `16.0 peak`, `c=4 4.5 tok/s`).
- **`v0.2.0` (`1e24aa2`):** SM121 Tensor Core prefill + CUDA Graphs + HeadScreen + `mtp.layers.0` (`18/18 ctest`, 0 warnings, `4K prefill 251 tok/s`, `33.6` peak, `96.0% GSM8K-25`, `46.0%` MTP accept). Diagnosed `stator_ple_gather_seconds = 977.81 s` NFS page-fault bottleneck.
- **`v0.3.0` (SM121 NVFP4 + Continuous Batched CUDA Graphs + `32K` + `--prefault-unwired` PLE + `O_DIRECT` SSD Cache):**
  - **Build & Tests:** Release `-DSTATOR_WERROR=ON` (`-j4`, `sm_121a`, CUDA `13.0.88`): **0 compiler/nvcc warnings**, **22/22 `ctest` PASS** (`28.43 s`), **`451 passed, 7 skipped` `pytest`**, `./scripts/check_kernel_prefixes.sh` OK.
  - **NVCC 13.0 `ULEA` Fix & Property Test:** Diagnosed `ptxas` `13.0.88` emitting 32-bit `ULEA` pointer truncation on `r >= 1` uniform `hc_inj` address computation in unrolled `qw4_nvfp4_gemv`; fixed via `#pragma unroll 1`, verified 0 `ULEA` instructions via `cuobjdump`, and added `P2` `nvfp4_gemv_exact` `hc_fuse=true` (`R >= 2`, dense + strided, bitwise `R`-row vs `1`-row parity) regression test in `tests/property/prop_nvfp4_kernels.cu`.
  - **Calibrated Bundle (`/mnt/models/stator/qwen4-35b-a3b-nvfp4.stator`):** `41.73 GiB` total (`22.659 GiB` wired zero-copy pre-stacked `[E, ...]` + `19.074 GiB` unwired PLE). With `--prefault-unwired` + `8 GiB` KV, `spark1` held **`82–84 GiB` available OS RAM** (`0` swap) and reduced cumulative PLE gather time **2,700×** (`977.81 s` -> `0.23–0.36 s`).
  - **Verification (`Qwen4-35B-A3B-NVFP4`):**
    - `KL21` vs HF BF16: Short **`0.128892`** (`top1=85.03%`, `nonfinite=0`), Long **`0.051788`** (`top1=87.47%`, `nonfinite=0`).
    - Live `T=0` `spec_off == spec_mtp`: character-for-character 0-diff match.
  - **`localeval` (`spark1`, `2411 MHz`, `12.84–13.77 W`, `56–61 °C`):**
    - `--spec off`: `125t` **`186 tok/s`** / `27.5` dec, `1001t` **`330 tok/s`** (`372` marg) / `25.5` dec, `4099t` **`335 tok/s`** / `23.4` dec, `c=4` **`24.1 tok/s`** (`5.36x` `v0.1.0`), `c=16` **`14.3 tok/s`**, `33.8K` **`314 tok/s`** prefill / **`22.9 tok/s`** decode (`b6128676`, `f5832cb9`, `00ead8e0`).
    - `--spec mtp`: `126t` **`29.5 tok/s`** (`43.1` peak), `999t` **`374`** marg / `27.5` dec (`41.0` peak), `4097t` **`333`** prefill / **`27.2` dec** (`42.3` peak, `43.6` max), `c=4` `17.4 tok/s`, **`GSM8K-25 = 0.920` (`23/25`, `154.0 s` wall = `5.27x` faster than `v0.2.0`, `32.3` inc. dec, `46.1%` MTP accept)** (`f0320d8a`, `7d42a2e0`).

## Open Questions / Blockers
- Decode batch scaling at `c=16` (`14.3` vs `24.1 tok/s` at `c=4`) runs `nvfp4_moe_exact` over union experts (~112/256 unique experts per layer); future `R >= 8` MMA MoE threshold tuning / grouped NVFP4 tensor-core decode can push `c=16` higher.
- Next phases: 2× DGX Spark `TP=2` (`spark1,spark2` over ConnectX-7 RoCE) and `Inkling2` model family bring-up.

## Next Steps
1. Tune `nvfp4_moe_mma` union-row dispatch threshold for `c=8..16` batch decode.
2. Implement `TP=2` NCCL/RoCE ring all-reduce path across `spark1,spark2`.
3. Bring up `Inkling2` (`thinkingmachines/Inkling-2-Mini`) reusing `stator` core (`KL21`, `DFlash2`/`DSpark`).
