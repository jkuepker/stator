# STATE.md — `stator`

**Last Updated:** 2026-12-06
**Branch:** `main` (`v0.1.0` Milestone 1 complete; starting Phase 2 `v0.2.0`)

## Current Focus

**Milestone 1 (`v0.1.0` — IEEE-strict `Qwen4-35B-A3B-FP8` MVP on GB10) COMPLETE & VERIFIED.**
Proceeding directly to **Phase 2 (`v0.2.0`)**: `sm_121a` Tensor Core prefill (`*_mma.cu` / `*_prefill.cu`), full `cudaGraphExec_t` decode/verify capture via `StepControlBlock` + L2 persistence + FP8 `HeadScreen`, and tuned built-in `mtp.layers.0` speculative decoding.

## Completed & Key Decisions

- **Phase 0 (`b7afdaa`, `7b319bd`):** `spark1` probe (`fleetq #15958`–`#15960`), architecture blueprint, GB10 roofline roadmap, and `unanimis` `850083b0-f962-4008-ba0d-308c9919d15c` approved. Option B (`Qwen4-35B-A3B-FP8` first) selected.
- **Milestone 1 (`v0.1.0`):**
  - Core native C++20 + CUDA (`sm_121a`) runtime (`src/cuda/`, `src/format/`, `src/kernels/`, `src/cache/`, `src/tokenizer/`, `src/server/`, `src/models/registry.cpp`, `src/models/qwen4/`).
  - Bug fixes & property tests added per mandate:
    - Fixed GCC 13 `-Werror=dangling-pointer=` `simdjson` temporary range-for lifetimes (`tests/property/prop_cache_tokenizer.cpp` `PROP 6`).
    - Fixed `test_registry.cpp:74` uint64 addition overflow in test helper + added `Qwen4Backend::create_tokenizer` tiktoken<->HF fallback + randomized property test in `tests/common/test_registry.cpp`.
    - Fixed `Qwen4StateCodec` partial-page KV capture/restore stride (`[page, slot, Hk, Dh]` matching `qw4_kv_addr`) + randomized property test in `tests/qwen4/test_qwen4_state.cpp`.
    - Added test-only discrete-decision dumps (`collect_decisions`: `qsa_sel`, `qsa_count`, `router_ids`) to `src/models/qwen4/qwen4_graph.{hpp,cpp}` and ported Dynamo's exact decision parity/tie-propagation gate to `tests/qwen4/test_qwen4_forward.cpp`; added small-budget QSA sparse tie-breaking property test in `tests/property/prop_qwen4_kernels.cu`.
  - **Build & Tests (`fleetq #16020`):** Release `-DSTATOR_WERROR=ON` (`sm_121a`), **0 warnings**, **13/13 `ctest` PASS** (`16.17s`), `./scripts/check_kernel_prefixes.sh` OK.
  - **GB10 Microbench (`fleetq #16021`):** `cudaMalloc` D2D `241.30 GB/s` (Managed `166.55`), BF16 GEMV `239.56 GB/s` (Managed `161.57`), BF16 GEMM `99.26 TFLOPS` (`n=2048`), FP8 GEMM `213.30 TFLOPS` (`n=8192`).
  - **Full `Qwen4-35B-A3B-FP8` Verification (`fleetq #16022`):**
    - Memory: `36.12 GiB` wired + `19.07 GiB` unwired PLE `mmap` + `8 GiB` KV (`40–42 GiB` free OS RAM, `0` swap, `earlyoom: active`).
    - `3x golden-dump`: `0` byte diff across logprob rows; `hf-short-top20` `mean_kl21 = 0.074985`, `top1 = 91.42%`, `conf_miss = 3/312` (30% tighter than HF self-noise `0.106548`); `hf-long-top20` (`long_architecture`, `n=407`) `mean_kl21 = 0.019548`, `top1 = 92.63%`.
    - `localeval speed` (`20261205-230210-adhoc-stator-v0.1.0-qwen4-fp8`, `unanimis` `1f6f7636-ac32-4dda-a427-588456bf61d3`): `125t` `pf=21 dec=5.6`, `1004t` `pf=84 (marg 145) dec=9.9`, `4100t` `pf=116 (marg 133) dec=11.5 (peak 16.0)`, `c=4` `agg=4.5 (1.7/stream)`. Telemetry: `2398–2437 MHz`, `43–48 °C`.
  - Rendered `docs/assets/stator-bench.png` and created `README.md`.

## Open Questions / Key Optimization Targets for Phase 2

1. **Prefill & Decode Latency in `v0.1.0`:** First-touch NFS PLE `mmap` faults + scalar IEEE-strict GEMV prefill (`116–145 tok/s`) and un-graphed decode launches (`11.5 tok/s`) leave huge headroom. Phase 2 adds Tensor Core MMA prefill (`sm_121a`), `cudaGraphExec_t` decode capture, L2 persistence, and `mtp.layers.0` speculative decoding.
2. **Storage:** Keep `spark1:/` clean (`~198 GB` free); raw/large bundles live under `/mnt/models/stator/`.

## Next Steps

1. Execute Phase 2 (`v0.2.0`) via `/hybrid-swarm`: `sm121-prefill` + `cuda-graphs-decode` + `qwen4-mtp` + `reviewer`, verify 0 warnings, `ctest`, `T=0` `0`-bit `off == mtp`, and `localeval` (`speed` + `GSM8K-25`).
2. Update `docs/assets/stator-bench.png`, `README.md`, `STATE.md`, `unanimis`, and tag `v0.2.0`.
3. Execute Phase 3 (`v0.3.0`) via `/hybrid-swarm`: `batch-longctx` (`c=4/c=16`, `32K–128K` SSD cache) + `qwen4-nvfp4` (`~20.5 GiB` calibrated NVFP4 + native `sm_121a` `mxf4nvf4` kernels), verify + `localeval` + `GSM8K-25`, tag `v0.3.0`, and present final report + X post.

## Reverted Losers (Do Not Retry)

*(None yet.)*
