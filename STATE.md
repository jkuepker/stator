# `STATE.md` — `stator`

## Current Focus
- **Active Milestone:** Phase 10 (`v0.10.0` — `W4A8` MoE Prefill MMA + `m16n8k16` TC QSA Attention + `prefill_chunk=2048` + Grouped-GEMV Prefetch + Multi-GEMV Decode + Dirty-Only Page-Table Sync + Lockstep-Free Async MTP + Burst Admission Packing) COMPLETE & VERIFIED on `spark2` (`NVIDIA GB10 / sm_121a`, `121.69 GiB` unified LPDDR5X).
- **Next Major Phases:** Multi-Spark `TP=2` over ConnectX-7 RoCE (`spark1,spark2`) and `Inkling2` (`thinkingmachines/Inkling-2-Mini`) bring-up.

## Completed & Key Decisions
- **`v0.1.0` (`3aa80af`):** IEEE-strict eager FP8 MVP (`13/13 ctest`, 0 warnings, `4K prefill 116 tok/s`, `decode 11.5 tok/s`, `c=4 4.5 tok/s`).
- **`v0.2.0` (`1e24aa2`):** SM121 TC prefill + CUDA Graphs + HeadScreen + `mtp.layers.0` (`18/18 ctest`, `4K prefill 251 tok/s`, `96.0% GSM8K-25`). Diagnosed `977.81 s` NFS PLE bottleneck.
- **`v0.3.0` (`9b790cd`):** Pre-stacked calibrated NVFP4 + batched CUDA Graphs + `32K` + `--prefault-unwired` (`22/22 ctest`, PLE `0.23–0.36 s`, `4K prefill 335 tok/s`, `decode 29.5 tok/s`, `c=4 24.1 tok/s`, `33.8K 22.9 tok/s`, `92.0% GSM8K-25`).
- **`v0.4.0` (`f69dc8a`):** GB10 Roofline Kernels (`hc_read` TC, SMEM `qw4_moe_combine`, vectorized `qw4_gdn_chunk`, `BM=32`, prewarmed batched TC/MMA, 128B `qw4n_dot_rows_vec` + `qw4_bf16_gemv_smalln`, 16-warp `uint4` attention; `4K prefill 879 tok/s` / `1,197 marg`, `decode 33.8`, `c=4 39.9`, `c=16 24.8`, `GSM8K-25 = 0.920` / `118.6 s`).
- **`v0.5.0` (`28390ee`):** SM121 native FP4/FP8 PTX (`cvt.rn.f16x2.{e2m1x2,e4m3x2}`), `R=1` decode kernels (`256.7 GB/s`), adaptive `BM=16/32/64`, batched `HeadScreen`, `c=16` sampler fix + burst admission (`4K prefill 1,009 tok/s` / `1,396 marg`, `124t decode 36.9 off / 39.5 mtp`, `c=4 51.6`, `c=16 61.0`, `GSM8K-25 = 0.920` / `98.5 s`).
- **`v0.6.0` (`e180dcf`):** `FP8_PerRow` dense repack (`weight_tier=2`, `1.52 GiB` saved), `cuBLASLt` `213 TFLOPS` FP8 prefill, grouped-GEMV `c=16` MoE + 256-thread `BM=32`, vectorized `float2`/`uint4` GDN/KV/Norm (`--spec off`: `124t 53.4 tok/s`, `c=4 57.8`, `c=16 73.9`, `32K 48.6`; `GSM8K-25 = 0.960` / `76.2 s`).
- **`v0.7.0` (`4e0374e`):** Fast MTP (Verify `HeadScreen` + NVFP4 draft + deferred `j=K` + `K=3`), `float2` `__ldcs`/`__stcs` GDN (`0` spills), SMEM `R=2..8` verify kernels, opt-in SM121 `mxf4nvf4.block_scale` (`--spec mtp`: `123t 67.3 tok/s`, `1K 65.4`, `4K 57.2`, `GSM8K-50 = 0.900` / `45/50` @ `76.4` inc. dec; `--spec off`: `124t 53.0`, `c=4 57.2`, `c=16 74.6`, `32K 48.2`).
- **`v0.8.0` (`8d4236a`):** Full-NVFP4 Dense/MTP (`weight_tier=3`, `20.241 GiB` wired + `19.074 GiB` unwired PLE), W4A8 (`>=32` rows), 2-Tier non-`.ftz` NVFP4-First `HeadScreen`, `R=16` GEMV, MTP `c>=2` auto-batch (`--spec mtp`: `123t 67.8`, `1K 70.2`, `4K 65.0`, `c=4 58.6`, `GSM8K-50 = 0.980` / `49/50`; `--spec off`: `122t 67.1`, `1K 65.6`, `4K 60.8`, `33.9K 59.9`, `c=16 63.5`).
- **`v0.9.0` (`6a81acd`):** `c=1` NVFP4 `vec16` + Quarter-Dequant (`wf[8]`) + `bf16_gemv_pair` + Persistent `HeadScreen` + Sliding-Window `DraftShortlistGuard` (`7.45x`) + Adaptive `K=2` MTP + Commit Graph (`--spec mtp`: `128t 92.2`, `1K 99.8`, `4K 74.3`, `c=4 60.7`, `GSM8K-50 = 0.960` / `176.3 s`; `--spec off`: `126t 75.6`, `1K 74.8`, `4K 68.4`, `32K 67.9 srv`, `c=4 62.1`, `c=16 61.6`).
- **`v0.10.0` (`W4A8` MoE Prefill + `m16n8k16` TC QSA + `prefill_chunk=2048` + Async MTP + Multi-GEMV Batch):**
  - **Kernels & Engine (`qw4_nvfp4_mma.cu`, `qw4_qsa_prefill.cu`, `qwen4_graph.cpp`, `qwen4_backend.cpp`, `kv_pool.cpp`):** `m16n8k32 e4m3` W4A8 MoE prefill (`rows > 32`), 2-deep grouped-GEMV prefetch, `m16n8k16` BF16 Tensor Core dense QSA prefill (`Bc=64`, `ldmatrix.x2.trans`, `48,000 B` SMEM), `kMaxPassRows=2048`, `decode_batch` `nvfp4_gemv_multi_exact`, dirty-only GPU page-table sync, sync-free steady-state MTP draft enqueue (`async_tail_inflight` removed from `spec_step` sync), and opt-in `STATOR_V10_INTERLEAVE=1` FCFS scheduler (`P9` verified).
  - **Audits, Tests & `localeval` (`spark2` GB10, `2398–2405 MHz`, `53–55 GiB` avail):** `0` warnings (`-DSTATOR_WERROR=ON`), **`22/22` `ctest` (`61.0 s`)**, **`0` `compute-sanitizer` errors** across all 8 suites (`286 + 300 + test_qwen4_cuda_graph + 319 + 765 + 245 + prop_batch_longctx + 44`), `533` pytest passed (`8` skipped), `0` `TCGEN|UTMA`, `0` `.ftz`, `0` `ULEA+UIADD3.64`, `LOCAL: 0` across all 4 `.cu.o`. `KL21` `short 0.229254` / `long 0.122955` (`0` nonfinite).
  - **`localeval --spec off` (`fb25d0c4`, `2df5e11c`):** `4K prefill` **`1,084`** (`+18.9%` vs `v0.9.0` `912`, `1,150` marg), `1K prefill` **`917`** (`1,296` marg), `127t prefill` `305`, **`33.9K` prefill `856`** (`39.66 s` TTFT, **`+13.8%`** vs `752`), `c=1` decode `69.8` (`4K`) / `76.1` (`1K`) / `78.1` srv (`127t`), **`c=4` `64.2` agg**, **`c=16` `62.8` agg**.
  - **`localeval --spec mtp` (`8a5e036e`, `02a0278a`):** `4K prefill` **`1,041`** (`+18.8%` vs `876`), `1K prefill` **`921`** (`1,349` marg), `4K decode` **`81.4`** (`+9.6%` vs `74.3`, `82.0` srv, `97.8` peak), `1K decode` `89.1` (`90.9` srv, `120.1` peak), `126t` `88.1` srv (`175.3` cli SSE spread), **`c=4` `65.1` agg** (`+7.2%` vs `60.7`), **`GSM8K-50 = 0.960` (`48/50`, `0` errors, `112.8` inc. dec, `161.1 s` wall = `-15.2 s` vs `v0.9.0`)**.

## Reverted Losers
- **`kDenseW4A8MinRows = 16` (`v0.8.0`):** `c=16` W4A8 measured `62.4` vs `64.5 tok/s` (`-3.3%`). Reverted to `kDenseW4A8MinRows = 32`.
- **`nvfp4-c1-roofline` (`v0.10.0` Wave 1, `RO=4/2` & `R=1` no-SMEM):** Regressed `c=1 --spec off` from `77.7 -> 74.5 tok/s` (`-4.1%`; `STATOR_NO_V10_R1_NOSMEM=1` `76.4`). Reverted `qw4_nvfp4_exact.cu` and `qw4_nvfp4_dispatch.*` to `6a81acd`.
- **`qw4_fp8row_mma.cu` epilogue & quantizer vectorization (`v0.10.0` Wave 2, `020faa5`):** Regressed across every regime (`4K` prefill `1,078 -> 1,057`, `1K` prefill `904 -> 889`, `1024 c=4` `54.3 -> 52.8`, `128 c=16` `95.1 -> 93.8`). Reverted (`65f8fbd`).
- **Default-ON chunked prefill–decode interleaving (`v0.10.0` Wave 1, `busy_chunk=256` micro-slicing):** Regressed concurrent bursts (`1024 c=4` `62.1 -> 52.8`, `-15.0%`; `--spec mtp c=4` `60.7 -> 51.6`; `128 c=16` `96.2 -> 93.8`). Demoted to opt-in `STATOR_V10_INTERLEAVE=1` (`d1b1afe`).

## Open Questions / Blockers
- Pre-existing `v0.8.0` 1-ULP near-tie difference between `decode_batch (B=4)` and `decode_one (B=1)` on `Qwen4-35B-A3B` (`Prompt 2` `"delivery guarantee"` vs `"delivery guarantees"` across `B=4` vs `B=1` on `off`, while `prop_mtp_parity` proves deterministic C++ `off == mtp`).

## Next Steps
1. Implement `TP=2` RoCE all-reduce path across `spark1,spark2` (`fleetq --host spark1,spark2 --each`).
2. Bring up `Inkling2` (`thinkingmachines/Inkling-2-Mini`) reusing `stator` core (`KL21`, `DFlash2`/`DSpark`, `NVFP4`).
