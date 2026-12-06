# `STATE.md` — `stator`

## Current Focus
- **Active Milestone:** Phase 2 (`v0.2.0`) COMPLETE & TAGGED; advancing to **Phase 3 (`v0.3.0`)**: continuous multi-sequence batched decode (`c=4 / c=16`), `32K–128K` context + `O_DIRECT` SSD prefix cache, and calibrated pre-stacked `qwen4-nvfp4` (`~20.5 GiB` wired + native `sm_121a` `mxf4nvf4` kernels + `--prefault-unwired` PLE).
- **Hardware Target:** `spark1` (`NVIDIA GB10 / sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5X, `earlyoom=active`, `missioncntrl-guidance` ~34 GiB standing).

## Completed & Key Decisions
- **`v0.1.0` (`3aa80af`):** IEEE-strict eager MVP (`13/13 ctest`, 0 warnings, `KL21 = 0.0750 / 0.0195`, `4K prefill 116 tok/s`, `decode 11.5 tok/s`, `16.0 peak`, `c=4 4.5 tok/s`).
- **`v0.2.0` (SM121 Tensor Core Prefill + CUDA Graphs + HeadScreen + MTP):**
  - **Build & Tests:** Release `-DSTATOR_WERROR=ON` (`-j4`, `sm_121a`): **0 compiler/nvcc warnings**, **18/18 `ctest` PASS** (`20.07 s`), including `prop_mtp_parity`, `prop_qwen4_cuda_graph`, `prop_qwen4_prefill`, `test_qwen4_cuda_graph`, `test_qwen4_prefill_mma`.
  - **Verification (`Qwen4-35B-A3B-FP8`):** Short `KL21 = 0.072966` (`top1=90.02%`, `conf_miss=3/312`), long `KL21 = 0.019786` (`top1=92.14%`, `conf_miss=0/159`); live `T=0` `spec_off == spec_mtp` 0-bit identical; `/server_info` reports `"cuda_graphs_on": true`.
  - **`localeval` (`spark1`, `2398 MHz`, `11.19–11.43 W`, `46–48 °C`):**
    - `--spec off`: `4K prefill = 251 tok/s` (`320` marginal, `2.16x` `v0.1.0`, `TTFT 16.36s`), `1K prefill = 147` (`292` marginal), `c=1` peak burst `33.6 tok/s` (`c=4 7.4 tok/s`), median `8.4–8.9 tok/s`.
    - `--spec mtp`: `4K prefill = 238 tok/s` (`275–530` marginal), **`GSM8K-25 = 0.960` (`24/25`, `0` errors)**, **`46.0%` MTP accept rate (`2,774 / 6,030` across `1,677` drafts)**.
  - **Root-Cause Diagnostic (`v0.2.0` decode bottleneck):** `stator_ple_gather_seconds = 977.81 s` (~88% of server wall time, GPU idle at `11.2 W`!). With FP8 `.dynamo` + restacked experts consuming `~82 GiB` (`38–39 GiB` free), random tokens faulted cold 4 KB pages from the `19.074 GiB` unwired PLE `mmap` over `/mnt/models` NFS.

## Open Questions / Blockers
- Resolve NFS `ple_gather` bottleneck in Phase 3 (`v0.3.0`) via pre-stacked `NVFP4` (`~20.5 GiB` wired -> `~90 GiB` free OS RAM, fitting the full `19.074 GiB` PLE slab in local page cache via `--prefault-unwired`).
- Re-benchmark `TP=2` across `spark1,spark2` (`sm_121a` RoCE) after `v0.3.0`.

## Next Steps
1. Implement Phase 3 (`v0.3.0`) via `/hybrid-swarm`: `batch-longctx` (`c=4/c=16` batched CUDA Graphs, `32K–128K`, `O_DIRECT` SSD prefix cache) and `qwen4-nvfp4` (offline calibrated `requant_nvfp4.py`, `~20.5 GiB` pre-stacked, `sm_121a` `mxf4nvf4` kernels — NO `tcgen05`/TMEM).
2. Build & run 100% `ctest` + `pytest`, repack NVFP4 bundle, run `localeval` (`c=1/4/16`, `32K`, `NVFP4 + MTP + --prefault-unwired`, `GSM8K-25`).
3. Update `docs/assets/stator-bench.png`, `README.md`, `STATE.md`, `unanimis`, tag `v0.3.0`, clean up swarm & `.worktrees/`, and present final summary + X post.
