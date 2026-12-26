# AGENTS.md — `stator` (Multi-Model Native CUDA / Blackwell Inference Engine)

Ground-up, pure-native **C++20 + CUDA C++ / PTX / CUTLASS (`sm_121a`)** multi-model inference engine for NVIDIA Blackwell platforms — starting with **DGX Spark (`GB10`, 121 GiB coherent unified LPDDR5X ~273 GB/s, 48 SMs, native hardware FP4 `nvfp4` / FP8 `e4m3` / BF16)** and architected to scale to **2× DGX Spark `TP=2`** over ConnectX-7 RoCE and `sm_120a` / `sm_100a` / `sm_90a` GPUs.

`stator` is the NVIDIA counterpart to `/opt/code/dynamo` (Apple Silicon Metal 4, `v2.0.0-m1`) and `/opt/code/inkling-2-mini-dynamo` (`v0.18.0`), serving multiple model families from one native runtime:

- **`Inkling2`** — `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`: 48-visit looped MoE, 128 experts top-8, 40 SWA + 8 Full, `NVFP4` / `P12` / `EXL3`, `DFlash2` + `DSpark` + tree verify, `WHT-Q4` & `BF16` up to `1M` ctx).
- **`Qwen4`** — `Qwen/Qwen4-35B-A3B-FP8` & BF16 text-only v1 (skip `model.visual.*`; 40 layers: 30× Gated DeltaNet + 10× Full Gated Attention w/ Sparse QSA Indexer, 4-stream Hyper-Connections, Layer-1 unwired `10M` N-gram PLE, 256 experts top-8 + gated shared expert, built-in 1-layer `mtp.layers.0`).

Blueprints & contracts:
- Architecture blueprint: [docs/plans/2026-12-05-stator-architecture.md](docs/plans/2026-12-05-stator-architecture.md)
- GB10 roofline & roadmap: [docs/plans/2026-12-05-gb10-roofline-and-roadmap.md](docs/plans/2026-12-05-gb10-roofline-and-roadmap.md)
- Authoritative math contracts: `/opt/code/inkling-2-mini-dynamo/docs/plans/kernel-math-contracts.md` (`Inkling2`) and `/opt/code/dynamo/docs/plans/2026-12-04-qwen4-math-contracts.md` (`Qwen4`)
- Live state: [STATE.md](STATE.md)

---

## 1. Core Engineering & Build Rules

1. **Pure native runtime (`stator-serve`, `stator-bench`):**
   - Pure C++20 + CUDA C++ / PTX / CUTLASS (`sm_121a`). **Zero Python, zero PyTorch, zero GC in the serving hot path.**
   - **Offline tooling only under `tools/`:** Python 3.11+ (`numpy`, `safetensors`, optional `torch`) for `.stator` weight repacking, quantization, golden-logit generation, and `KL21` verification. Python never runs inside `stator-serve`.
2. **Build & 0-warning gate:**
   - CMake (`>= 3.28`) + Ninja, Release, `-Wall -Wextra -Wno-unused-parameter` on C++20, `-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter` + `-Werror` (when `-DSTATOR_WERROR=ON`) on `nvcc`.
   - **0 host compiler warnings and 0 `nvcc` warnings** on every commit.
   - Standard Spark build command (capped at `-j4` for OOM safety):
     `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTATOR_WERROR=ON && cmake --build build -j4 && (cd build && ctest --output-on-failure)`
3. **Blackwell `SM121` (`sm_121a`) ISA rule:**
   - Target `sm_121a` (`-gencode=arch=compute_121a,code=sm_121a`) primarily, with clean arch-capability dispatch hooks for `sm_120a` / `sm_100a` / `sm_90a` via `STATOR_CUDA_ARCHS`.
   - **NO `tcgen05` / TMEM on `sm_121a`:** GB10 (`SM121`, consumer/edge Blackwell like `SM120`) uses **warp-level Blackwell MMA** (`mma.sync.aligned.kind::mxf4nvf4.block_scale`, `mxf8f6f4`, `m16n8k32` FP8, `m16n8k16` BF16) and `cp.async` / TMA where supported — **never** `tcgen05.*` / TMEM instructions (`sm_100a` datacenter Blackwell only). Guard any future `sm_100a` path behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000`.
4. **Strict vs fast-math compilation split (enforced by CMake filename rule):**
   - Files matching `*_mma.cu`, `*_prefill.cu`, or `*_screen.cu` may enable fast math (`--use_fast_math` / `-ffast-math`) only where permitted by the family math contract.
   - **Everything else** (`*_exact.cu`, decode/verify GEMVs, sampler, Gated DeltaNet recurrence & replay, conv1d, norms, routing) compiles **IEEE-strict** (`--use_fast_math` FORBIDDEN; no `__expf`, `__tanhf`, or `--ftz=true` on exact paths).
5. **Kernel naming & prefix rule:**
   - Common kernels: `st_*`; Inkling2: `ink_*`; Qwen4: `qw4_*`. Enforce via `scripts/check_kernel_prefixes.sh`.
6. **Property-Test Mandate (STRICT):**
   - **Every bug discovered and fixed MUST be turned into an automated property test** before merge:
     - C++/CUDA bugs: add a deterministic-seed randomized property test under `tests/property/` (testing invariants across randomized shapes, edge values, `R=1..8` equivalence, alignment offsets, or failure states).
     - Python offline packer/tool bugs: add a `hypothesis` (or seeded property) test under `tools/tests/`.
7. **Token efficiency & right-sized model routing:**
   - Every session, subagent, and swarm lane must minimize wasted tokens (targeted line-range reads, batched independent tool calls, concise diffs/outputs, no redundant re-reads or re-checks).
   - Match the model to task complexity: use lightweight/fast models (`flash_lite`/`flash` or local/light delegated workers) for mechanical edits, boilerplate, searches, and log parsing; reserve top reasoning models for architecture, `sm_121a` CUDA/PTX kernels, numerics, and complex debugging; use `hybrid-swarm` / `model-delegate` when parallel offload fits.

---

## 2. DGX Spark (`spark1` / `spark2`) Fleet & OOM Safety Rules (STRICT)

1. **Always use `fleetq`:**
   - Fleet Spark boxes are `spark1` (`spark-4e77`, standing `spark1-architect` ~34 GB: `architect, reviewer`) and `spark2` (`spark-fa00`, standing `spark2-coder` ~48 GB: `coder`).
   - Every build, test, server launch, or benchmark on `spark1`/`spark2` MUST run under `fleetq run --host <h> --expect <MIN> [--mem <PEAK_GB>] [--load ...|--quiet ...] [--takes-down <role>] --label "..." -- <cmd>`.
   - Multi-Spark `TP=2` is ONE job (`--host spark1,spark2 --mem spark1=...,spark2=... --each`).
   - **Never** use `--no-queue` or `--force`. Only use `--takes-down <role>` when memory requires it, and always restore the standing service before releasing.
2. **OOM Protection (GB10 swaps and hangs on OOM!):**
   - GB10 has **121 GiB** unified RAM shared by CPU and GPU. Exhausting it triggers swap thrashing and hard box hangs.
   - Pre-flight budget on every run/build:
     `weights + KV pool + standing services (fleetq status) + compile headroom (~8 GB × parallel nvcc jobs) + 10 GB OS (15 GB if earlyoom inactive) <= 121 GB`
   - Cap `nvcc` build parallelism to **`-j4`** (`MAX_JOBS=4`, `CMAKE_BUILD_PARALLEL_LEVEL=4`).
   - Poll `free -g` on first launches and heavy builds; **abort immediately if available RAM drops below `10 GB`**.
   - Check `systemctl is-active earlyoom` before heavy runs (`spark1` verified `active` 2026-12-05).
3. **Linux Memory & Storage Discipline:**
   - **No double-buffering wired weights:** Read wired weight slabs via `O_DIRECT` + `posix_fadvise(..., POSIX_FADV_DONTNEED)` directly into aligned buffers / `cudaMalloc` (never leave GBs pinned in both page cache and GPU allocations).
   - **Unwired demand-paged slabs:** Map giant sparse tables (Qwen4's `19.074 GiB` PLE n-gram table) via `mmap(PROT_READ, MAP_PRIVATE)` with `madvise(..., MADV_RANDOM)` so the Linux kernel can reclaim cold pages under pressure.
   - **KV pool hard cap:** Reserve/allocate paged KV slabs up to an explicit `--kv-budget-gb` checked against `/proc/meminfo` `MemAvailable` at startup.
   - **Disk headroom:** `spark1` `/` has only `~198 GB` free (95% used). Keep raw HF checkpoints and large test artifacts on `/mnt/models` (`15 TB` free NFS), and keep builds/worktrees inside `<repo>/.worktrees/<task>/` (never `/tmp` or outside the repo).

---

## 3. Multi-Model Architecture Rules (Zero Hot-Path Overhead)

1. **Virtual dispatch only at coarse boundaries:**
   - Startup (`ModelRegistry::resolve` → `ModelBackend::create_engine / create_tokenizer / create_chat_template / create_reasoning_parser`), request admission (`Engine::submit`, `eval_prompt_logprobs`, `KVCacheManager`), and step boundaries (`RecurrentStateCodec::capture/restore`, slot cursor updates).
   - Concrete engines (`InklingEngine`, `Qwen4Engine`) are `final` (`static_assert(std::is_final_v<...>)`). Layer/visit/kernel loops are monomorphic direct calls: no virtuals, no `std::function`, no per-layer heap allocation, no string/map lookups.
2. **Explicit registration:** `src/models/registry.cpp` maps `ModelFamily` → factory with an exhaustive `switch` (`-Wswitch` + `-Werror` enforces coverage). No static self-registration.
3. **Family isolation:** Family constants live only in `namespace stator::inkling2` / `namespace stator::qwen4` under `src/models/<family>/`. `include/stator/` and `src/{cuda,format,kernels,cache,tokenizer,server}/` must **never** include family headers or hardcode family constants (vocab, head_dim, layer counts, special token ids). Geometry flows via `KVGeometrySpec`, `BundleInfo`, and `Tokenizer::special_ids()`.
4. **CUDA Graph capture (`cudaGraphExec_t`):**
   - Decode and `R=1..8` verify steps capture into `CudaGraphPool` keyed by `(family_step_kind, R, batch_bucket, spec_mode)`.
   - Positions, page-table pointers, sequence lengths, and draft inputs live in pre-allocated device metadata buffers updated via a single tiny async H2D copy before `cudaGraphLaunch` — zero recapture as context grows.
5. **Bundle format (`STATOR01` + `DYNAMO01` v1/v2 read compatibility):**
   - `stator` natively reads `STATOR01` bundles and existing `DYNAMO01` (`.dynamo` v1/v2) bundles with `static_assert(sizeof)` / `static_assert(offsetof)` layout proofs on the 4096 B header and 256 B tensor descriptor.
6. **Cache fingerprints:** BLAKE3 SSD cache keys salt `model_family`, bundle `format_version`, weight tier, KV dtype, page size, and snapshot `layout_version`.

---

## 4. Module Layout (Disjoint Ownership for Parallel Lanes)

| # | Module | Owns | Tests |
|---|---|---|---|
| 1 | `cuda-runtime` | `src/cuda/`, `include/stator/cuda_ctx.hpp` | `tests/common/test_cuda_runtime.cpp` |
| 2 | `format` | `src/format/`, `include/stator/format.hpp`, `tools/common/stator_format.py` | `tests/common/test_format.cpp` |
| 3 | `kernels-common` | `src/kernels/`, `include/stator/kernels.hpp` | `tests/common/test_kernels_common.cu` |
| 4 | `cache` | `src/cache/`, `include/stator/kv_cache.hpp` | `tests/common/test_cache.cpp` |
| 5 | `tokenizer` | `src/tokenizer/`, `include/stator/tokenizer.hpp` | `tests/common/test_tokenizer.cpp` |
| 6 | `server` | `src/server/`, `src/main_serve.cpp` | `tests/common/test_server_contract.cpp` |
| 7 | `registry` | `src/models/registry.cpp`, `include/stator/{engine,model_registry,types}.hpp` | `tests/common/test_registry.cpp` |
| 8 | `model-inkling2` | `src/models/inkling2/`, `tools/packers/inkling2/` | `tests/inkling2/` |
| 9 | `model-qwen4` | `src/models/qwen4/`, `tools/packers/qwen4/` | `tests/qwen4/` |
| 10 | `property-bench` | `tests/property/`, `src/main_bench.cpp`, `tools/eval/`, `scripts/` | `tests/property/`, `tools/tests/` |

`CMakeLists.txt` and `cmake/` are coordinator-owned. Public headers in `include/stator/` change only with an explicit contract-change note.

---

## 5. Numerics, Verification & Benchmarking Discipline

- **Rows-exact (G0):** With `strict_rows_exact = true`, row `t` of an `R`-row verify pass (`R = 1..8`, `kMaxTokensPerStep = 8`) is **bit-identical** to a `1`-row decode at `pos0 + t` (Inkling tree verify allows `R = 12`).
- **`T = 0` spec parity (G1):** Greedy output with spec **off** is **0-bit-diff identical** to spec **on** (Inkling `DSpark`/`DFlash2`; Qwen4 `mtp.layers.0` via GDN commit-by-replay).
- **Mode B (`T > 0`) & softcap:** Exact rejection sampling with residual `norm(max(0, p - q))` and Philox4x32-10 PRNG. Inkling `30 * tanh(x / 30)` softcap applies before `T > 0` sampling/verify and `prompt_logprobs`.
- **Golden & KL21 gates (G2/G3):**
  - Inkling2: G2 short `<= 4e-3`, long `<= 6e-3`; KL21 baselines from Dynamo `v0.18.0` (`p12 <= 0.006295`, `turbo-v5 <= 0.008687`, `exl3 <= 0.053865`).
  - Qwen4: G2 vs HF BF16-activation eager (`4e-3` short, `6e-3` long, `8e-3` 32K, `1e-2` 256K).
- **OpenAI & Prometheus contract:** `/v1/chat/completions`, `/v1/completions` (`prompt_logprobs`), `/v1/models` (`max_model_len`), `/metrics` (`vllm:*` + `stator_*`, omitting `vllm:spec_decode_*` when spec is off), `/slots`, `/server_info`, `/health`.
- **Benchmarking:** All speed & quality sweeps use `localeval` (`/opt/code/deepeval`), logging `nvidia-smi` clocks/power/temp alongside every run, using paired A-B-B-A runs for `< 5%` claims, and recording results in `STATE.md` and `unanimis`.
- **Rollback flags:** Every risky optimization ships behind `STATOR_NO_<VER>_<NAME>=1` until verified across a release; record losing experiments under "Reverted Losers" in `STATE.md`.
