# STATE.md — `stator`

**Last Updated:** 2026-12-05
**Branch:** `main` (Phase 0 docs-only initialization)

## Current Focus

**Option B Approved (`2026-12-05`): `Qwen4-35B-A3B-FP8` first.**
Executing Milestone 1 (`v0.1.0` — Core CUDA Runtime + Qwen4-35B-A3B-FP8 Bit-Verified MVP on GB10) via `/hybrid-swarm` (`balanced`).

## Completed & Key Decisions

- **Phase 0 (`b7afdaa`):** `spark1` probe (`fleetq #15958`, `#15959`, `#15960`), architecture blueprint, GB10 roofline roadmap, and `unanimis` `850083b0-f962-4008-ba0d-308c9919d15c` approved. User selected **Option B (`Qwen4-35B-A3B-FP8` first)** and requested clean modern speed charts/tables in `README.md` + X post after each phase.

## Open Questions / Blockers

- **Decision Needed:** Approve Phase 0 blueprint and confirm Milestone 1 model order — **Inkling-2-Mini first** (recommended: contracts, golden logits, and coexisting `16–20 GB` bundles already exist) vs **Qwen4-35B-A3B-FP8 first**.
- **Storage Constraint:** `spark1 /` is at `95%` (`198 GB` free); raw HF models and large test artifacts must stay on `/mnt/models` NFS (`15 TB` free) with only active packed bundles on local NVMe.

## Next Steps

1. Receive user approval on Phase 0 blueprint and Milestone 1 target model order.
2. Begin Milestone 1 (`v0.1.0`): scaffold CMake/CUDA `sm_121a` build (`FetchContent` CUTLASS, `simdjson`, `llhttp`, `fmt`), `src/cuda/`, `src/format/`, `src/cache/`, `src/tokenizer/`, `src/server/`, `tests/property/`, and GB10 `stator-bench microbench`.

## Reverted Losers (Do Not Retry)

*(None yet — Phase 0 only.)*
