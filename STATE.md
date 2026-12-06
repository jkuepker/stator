# STATE.md — `stator`

**Last Updated:** 2026-12-05
**Branch:** `main` (Phase 0 docs-only initialization)

## Current Focus

**Phase 0 (Target Probe, Architecture Blueprint & GB10 Roofline Roadmap): COMPLETE — awaiting user approval before writing engine code.**

## Completed & Key Decisions

- **Live `spark1` (`spark-4e77`) Environment Probe (`fleetq #15958`, `#15959`, `#15960`):**
  - GPU: `NVIDIA GB10`, Compute Cap `12.1`, Driver `580.178.04`, `48` SMs, `1536` max threads/SM, `100 KiB` SMEM/SM (`99 KiB` opt-in/block), `24 MiB` L2, `2,418 MHz` nominal boost (`3,003 MHz` max), `8,533 MHz` × `256-bit` LPDDR5X (`273.06 GB/s` peak), `integrated=1`, `pageableMemoryAccessUsesHostPageTables=1`.
  - CUDA & Build Tools: CUDA `13.0.88` (`nvcc` verified for `sm_121a` and `sm_121f`), `libcublas-dev-13-0`, `cmake 3.28.3`, `ninja 1.13.2`, `g++ 13.3.0`, `clang++ 18.1.3`, `python3 3.12.3`, `uv 0.12.3`. No system CUTLASS, NCCL, `simdjson`, `llhttp`, or `fmt` packages — CMake `FetchContent` planned.
  - Memory & OOM Safety: `121 GiB` RAM (`77 GiB` free), `16 GiB` swap, **`earlyoom: active`**. Standing services: `spark1-vllm` (`~34 GB`), `spark2-vllm` (`~38 GB`).
  - Storage & RDMA: Local NVMe `/` has **`198 GB` free (95% full)**; NFS `/mnt/models` has `15 TB` free. 4 active ConnectX-7 RoCE HCAs (`rocep1s0f0`, `rocep1s0f1`, `roceP2p1s0f0`, `roceP2p1s0f1`).
- **Reference Audit (`/opt/code/dynamo` `v2.0.0-m1` & `/opt/code/inkling-2-mini-dynamo` `v0.18.0`):**
  - Mapped ~14.4K lines of portable C++20 host code (`tokenizer/`, `server/`, `cache/`, `format/`), Linux `O_DIRECT` + `mmap(MADV_RANDOM)` adaptations, `cudaGraphExec_t` device-indirection pool, `sm_121a` warp-level Blackwell MMA rules (no `tcgen05`/TMEM), and `tests/property/` mandatory bug-to-property-test harness.
- **Phase 0 Artifacts Created:**
  - [AGENTS.md](AGENTS.md)
  - [.gitignore](.gitignore)
  - [docs/plans/2026-12-05-stator-architecture.md](docs/plans/2026-12-05-stator-architecture.md)
  - [docs/plans/2026-12-05-gb10-roofline-and-roadmap.md](docs/plans/2026-12-05-gb10-roofline-and-roadmap.md)

## Open Questions / Blockers

- **Decision Needed:** Approve Phase 0 blueprint and confirm Milestone 1 model order — **Inkling-2-Mini first** (recommended: contracts, golden logits, and coexisting `16–20 GB` bundles already exist) vs **Qwen4-35B-A3B-FP8 first**.
- **Storage Constraint:** `spark1 /` is at `95%` (`198 GB` free); raw HF models and large test artifacts must stay on `/mnt/models` NFS (`15 TB` free) with only active packed bundles on local NVMe.

## Next Steps

1. Receive user approval on Phase 0 blueprint and Milestone 1 target model order.
2. Begin Milestone 1 (`v0.1.0`): scaffold CMake/CUDA `sm_121a` build (`FetchContent` CUTLASS, `simdjson`, `llhttp`, `fmt`), `src/cuda/`, `src/format/`, `src/cache/`, `src/tokenizer/`, `src/server/`, `tests/property/`, and GB10 `stator-bench microbench`.

## Reverted Losers (Do Not Retry)

*(None yet — Phase 0 only.)*
