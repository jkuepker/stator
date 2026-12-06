# Stator Architecture Blueprint: Multi-Model Native CUDA / Blackwell (`SM121`) Engine

- **Date:** `2026-12-05`
- **Status:** Phase 0 proposal — **awaiting user approval**. No engine C++/CUDA code exists yet.
- **Target Repo:** `/opt/code/stator`
- **Primary Target:** NVIDIA DGX Spark (`GB10`, `sm_121a`, 121 GiB coherent unified LPDDR5X, 48 SMs, 24 MiB L2, 5th-gen Blackwell Tensor Cores), scaling cleanly to `2× DGX Spark TP=2` over 4× ConnectX-7 RoCE and `sm_120a` / `sm_100a` / `sm_90a`.
- **Counterpart Reference:** `/opt/code/dynamo` (`v2.0.0-m1` @ `e31f3de`) and `/opt/code/inkling-2-mini-dynamo` (`v0.18.0` @ `664c957`).
- **Authoritative Math Contracts:**
  - `Inkling2`: `/opt/code/inkling-2-mini-dynamo/docs/plans/kernel-math-contracts.md`
  - `Qwen4`: `/opt/code/dynamo/docs/plans/2026-12-04-qwen4-math-contracts.md`
- **Engineering Rules:** [AGENTS.md](../../AGENTS.md)

---

## 0. Decisions at a Glance

| # | Decision | Rationale |
|---|---|---|
| D1 | **Explicit `switch` `ModelRegistry`** in `src/models/registry.cpp`; concrete engines `InklingEngine` and `Qwen4Engine` are `final` with monomorphic hot loops. | Zero dead-stripping in static archives, `-Wswitch` + `-Werror` compile-time exhaustiveness, and `< 0.01%` virtual dispatch cost (startup, admission, and step boundaries only). |
| D2 | **Family isolation:** `include/stator/` and `src/{cuda,format,kernels,cache,tokenizer,server}/` never include family headers or hardcode family constants. | Adding a third model family touches only `src/models/<family>/`, `tools/packers/<family>/`, `tests/<family>/`, and one `case` in `registry.cpp`. |
| D3 | **Dual bundle magic (`STATOR01` + `DYNAMO01` v1/v2 read compatibility)** preserving the 4096 B header and 256 B tensor descriptor byte layouts (`static_assert(sizeof)` / `static_assert(offsetof)`). | Existing `.dynamo` v1/v2 bundles load directly where weights are raw/standard (`p12`, `turbo-v5`, Qwen4 FP8), while `STATOR01` adds CUDA-native pre-swizzled CUTLASS NVFP4 scale layouts and `FP8_Block128` transposed layouts. |
| D4 | **Linux `O_DIRECT` + `POSIX_FADV_DONTNEED` for wired weights; `mmap(MADV_RANDOM)` for unwired slabs.** | GB10 has 121 GiB shared CPU+GPU RAM. Reading wired weights with `O_DIRECT` into GPU allocations avoids double-buffering in Linux page cache; keeping Qwen4's `19.074 GiB` PLE n-gram table unwired lets the OS reclaim cold pages under pressure. |
| D5 | **`cudaGraphExec_t` capture & device-indirection parameter updates** in `CudaGraphPool` keyed by `(family_step_kind, R, batch_bucket, spec_mode)`. | Eliminates host kernel-launch tax across Inkling's 48 visits and Qwen4's 40 layers without recapturing graphs as sequence length or physical page tables grow (metadata updated via one small async H2D copy before `cudaGraphLaunch`). |
| D6 | **`sm_121a` warp-level Blackwell MMA (`mma.sync`), NO `tcgen05`/TMEM.** | GB10 (`compute_cap 12.1`) uses Blackwell SM120/SM121 warp-level `mma.sync.aligned.kind::mxf4nvf4.block_scale` and `mxf8f6f4` — `tcgen05`/TMEM is `sm_100a` datacenter-only. Arch dispatch cleanly isolates `sm_121a`/`sm_120a` from future `sm_100a` and `sm_90a` paths. |
| D7 | **IEEE-strict vs fast-math compilation split enforced by `.cu` filename:** `*_mma.cu`, `*_prefill.cu`, `*_screen.cu` vs everything else IEEE-strict. | Guarantees `R=1..8` rows-exact decode/verify, exact GDN recurrence & commit-by-replay, Mode B rejection sampling, and `T=0` `0`-bit spec parity (`--use_fast_math` forbidden on exact paths). |
| D8 | **CMake `FetchContent` for missing system dependencies** (`CUTLASS`, `simdjson`, `llhttp`, `fmt`) with `STATOR_ENABLE_NCCL` gated for M3. | `spark1` has CUDA 13.0.88 + `libcublas-dev-13-0` + CMake 3.28.3 + Ninja + GCC 13.3, but no system CUTLASS, NCCL, simdjson, llhttp, or fmt packages (`fleetq #15958`). |
| D9 | **Pre-allocation `/proc/meminfo` OOM guard & virtual-reserved paged KV pool.** | GB10 swaps and hangs if 121 GiB is exhausted. `CudaDevice` enforces an explicit OS headroom floor (`10 GB` when `earlyoom` is active, `15 GB` otherwise) before every large allocation and caps KV slab growth to `--kv-budget-gb`. |
| D10 | **Explicit `CollectiveBackend` abstraction from day 1 (`NullCollective` for single-GPU; `NcclCollective` in M3).** | Keeps `src/models/` clean for `TP=2` across `spark1,spark2` (4× active ConnectX-7 RoCE HCAs) without polluting M1/M2 single-GPU hot paths. |
| D11 | **Mandatory property test for every bug fix (`tests/property/` & `tools/tests/`).** | Every discovered bug is captured as a deterministic-seed randomized invariant test (with minimal shrinking) so regressions cannot recur. |
| D12 | **Fix `dynamo` M2 carryover items from day 1.** | Parameterize `/v1/models` `owned_by` (`"stator"`), remove duplicate spec discovery in `main_serve.cpp`, branch on `kTensorUnwired` in `main_bench.cpp` bounds checks, and use overflow-safe `range_within` on `json_meta`. |

---

## 1. Target Directory Layout & Module Dependency Graph

```text
stator/
├── AGENTS.md
├── STATE.md
├── CMakeLists.txt
├── .gitignore
├── cmake/
│   ├── CudaBlackwell.cmake          # CUDA 13.0 + sm_121a/120a/100a/90a + strict/MMA file split
│   ├── StatorDeps.cmake             # FetchContent pinned CUTLASS, simdjson, llhttp, fmt, optional NCCL
│   └── StatorModules.cmake          # stator_add_module(), stator_add_family_tests(), property tests
├── include/stator/                  # PUBLIC, family-agnostic contracts ONLY
│   ├── types.hpp                    # DType, KVDtype, SpecMode, ArchTier, Status, SamplingParams, EngineConfig
│   ├── format.hpp                   # STATOR01 + DYNAMO01 header (4096 B) & desc (256 B), QuantKind, BundleInfo
│   ├── cuda_ctx.hpp                 # CudaDevice, CudaStream, CudaGraphPool, MemoryArena, BufferView, TokenFeedbackSlot
│   ├── collective.hpp               # CollectiveBackend (NullCollective M1/M2; NcclCollective M3 TP=2)
│   ├── kernels.hpp                  # QuantWeightView + common (st_*) CUDA dispatch contracts
│   ├── kv_cache.hpp                 # KVGeometrySpec, KVPoolGeometry, SequenceKVState, RecurrentStateSnapshot/Codec
│   ├── tokenizer.hpp                # Tokenizer, ChatTemplateRenderer, ReasoningStreamParser, JsonSchemaGrammar
│   ├── engine.hpp                   # Engine, GenerationRequest, PrometheusSnapshot, SlotStatus, ServerInfo, SuffixAutomaton
│   └── model_registry.hpp           # ModelBackend, ModelFactory, ModelDefaults, ModelRegistry
├── src/
│   ├── cuda/                        # device.cpp, stream.cpp, graph_pool.cpp, memory_arena.cpp, oom_guard.cpp,
│   │                                # collective_null.cpp, collective_nccl.cpp (M3), cuda_internal.hpp
│   ├── format/                      # bundle_header.cpp, bundle_mmap.cpp (O_DIRECT + unwired mmap), hash.cpp, json_meta.cpp
│   ├── kernels/                     # common CUDA/PTX/CUTLASS kernels:
│   │   ├── gemv_nvfp4_exact.cu      # IEEE-strict R=1..8 NVFP4 GEMV + union MoE
│   │   ├── gemv_fp8_b128_exact.cu   # IEEE-strict R=1..8 FP8_Block128 + FP8_PerRow GEMV
│   │   ├── gemv_bf16_p12_exact.cu   # IEEE-strict R=1..8 BF16 & P12 GEMV
│   │   ├── gemm_nvfp4_mma.cu        # CUTLASS/CuTe sm_121a block-scaled NVFP4 GEMM (M>=16)
│   │   ├── gemm_fp8_mma.cu          # CUTLASS/CuTe sm_121a FP8_Block128 & per-row GEMM (M>=16)
│   │   ├── gemm_bf16_mma.cu         # CUTLASS/CuTe / cuBLASLt BF16 GEMM (M>=16)
│   │   ├── attn_paged_exact.cu      # Split-K paged GQA decode/verify (Dh=128 & Dh=256, BF16 & WHT-Q4)
│   │   ├── attn_prefill.cu          # FlashAttention prefill (SWA/Full, causal/log-scale/gated)
│   │   ├── norms_exact.cu           # RMSNorm, zero-centered (1+w) RMSNorm, RMSNormGated, grouped HC norms
│   │   ├── sampler_exact.cu         # Mode B Philox4x32-10 rejection sampler + greedy argmax + softcap
│   │   ├── head_screen.cu           # FP8 HeadScreen (C_cap=64) greedy 1-row top-k filter
│   │   └── kernel_dispatch.cpp      # Arch-tier selector & shared dispatch wrappers
│   ├── cache/                       # kv_pool.cpp, radix_tree.cpp, ssd_store.cpp (O_DIRECT), snapshot_store.cpp,
│   │                                # scheduler.{hpp,cpp}, suffix_automaton.cpp, blake3.hpp, cache_internal.hpp
│   ├── tokenizer/                   # bpe_core.{hpp,cpp}, tiktoken_loader.cpp, hf_tokenizer_json.cpp,
│   │   │                            # pretok_o200k.cpp, pretok_qwen4.cpp, unicode_tables.hpp, json_grammar.cpp
│   │   ├── templates/               # inkling2_template.cpp, qwen4_template.cpp
│   │   └── parsers/                 # inkling2_parser.cpp, qwen4_parser.cpp
│   ├── server/                      # http_server.cpp, openai_api.cpp, metrics.cpp, server_internal.hpp
│   ├── models/
│   │   ├── registry.cpp             # Exhaustive ModelFamily switch + Engine::create shim
│   │   ├── inkling2/                # inkling2_backend.cpp, inkling2_config.*, inkling2_weights.*,
│   │   │   │                        # inkling_graph.*, dspark_drafter.*, dflash_drafter.*,
│   │   │   │                        # inkling2_state_codec.cpp, kernels/*.cu
│   │   └── qwen4/                   # qwen4_backend.cpp, qwen4_config.*, qwen4_weights.*, qwen4_graph.*,
│   │       │                        # qwen4_state_codec.cpp, qwen4_ple.*, qwen4_mtp.*, kernels/*.cu
│   ├── main_serve.cpp               # stator-serve
│   └── main_bench.cpp               # stator-bench (info | microbench | speed | golden-dump | ssd-bench | g0)
├── tools/                           # OFFLINE ONLY (Python 3.11+)
│   ├── common/                      # stator_format.py (reads/writes STATOR01 & DYNAMO01), dtypes.py, blake3_util.py
│   ├── packers/
│   │   ├── inkling2/                # pack_weights.py, p12_codec.py, nvfp4_repack.py, cutlass_swizzle.py, ...
│   │   └── qwen4/                   # pack_qwen4.py, ple_pack.py, requant_nvfp4.py (M3)
│   ├── eval/                        # verify_golden.py, kl21.py, qwen4_reference.py, qwen4_tiny.py
│   └── tests/                       # pytest + hypothesis property tests
├── tests/
│   ├── common/                      # test_cuda_runtime.cpp, test_format.cpp, test_kernels_common.cu,
│   │                                # test_cache.cpp, test_tokenizer.cpp, test_server_contract.cpp, test_registry.cpp
│   ├── property/                    # Property-test runner + PRNG/shrinking harness + regression properties
│   ├── inkling2/                    # test_inkling2_kernels.cu, test_inkling2_forward.cpp (--gpu, --test-1m)
│   └── qwen4/                       # test_qwen4_kernels.cu, test_qwen4_state.cpp, test_qwen4_forward.cpp (--gpu)
├── scripts/                         # fleetq wrappers, nvidia-smi clock/power logger, check_kernel_prefixes.sh
└── docs/plans/
```

**Enforced Layering & Link Graph:**
`stator_cuda` ← `stator_format`, `stator_kernels_common`, `stator_cache` ← `stator_model_<family>` ← `stator_models` (registry) ← `stator-serve` / `stator-bench`.
`stator_tokenizer` depends only on `stator_headers` and `simdjson`. `stator_server` depends on `stator_tokenizer`, `stator_headers`, `llhttp`, `fmt`, and `simdjson` (never links model libraries directly).

---

## 2. Reuse & Port Map from `/opt/code/dynamo` and `/opt/code/inkling-2-mini-dynamo`

The host modules in `/opt/code/dynamo` (`v2.0.0-m1`) are already cleanly factored away from Metal/macOS via public headers (`~14,400` lines of portable C++20 across `tokenizer/`, `server/`, `cache/`, and `format/`):

| Source in `dynamo` (Lines) | Target in `stator` | Action | Exact Platform / Carryover Delta |
|---|---|---|---|
| `src/tokenizer/` (6,524 L) | `src/tokenizer/` | **Direct Reuse** | Pure C++20 (`o200k` tiktoken, Qwen4 tiktoken + HF `tokenizer.json`, templates, reasoning/tool parsers, JSON grammar). Replace `dynamo::` namespace with `stator::` and `#ifdef DYNAMO_HAS_*` with `STATOR_HAS_*`. |
| `src/server/` (3,058 L) | `src/server/` | **Direct Reuse + Cleanup** | Pure C++20 POSIX sockets + `llhttp` + `simdjson` + `fmt`. Emit `vllm:*` + `stator_*` metrics (preserving `absent_is_off` on `vllm:spec_decode_*`). Fix hardcoded `"owned_by"` to `"stator"`. |
| `src/cache/` (4,840 L) | `src/cache/` | **Port** | Reuse `radix_tree.cpp`, `scheduler.{hpp,cpp}`, `suffix_automaton.cpp`, `blake3.hpp` verbatim. Port `kv_pool.cpp`, `snapshot_store.cpp`, `ssd_store.cpp`: replace `MetalDevice`/`MetalCommandStream`/`MetalBuffer` with `CudaDevice`/`CudaStream`/`CudaBuffer`; replace `F_NOCACHE`/`F_RDAHEAD` with Linux `O_DIRECT` (fallback `POSIX_FADV_DONTNEED` when `ssd_cache_dir` is on NFS/non-`O_DIRECT` FS) and `4096 B`/`16384 B` alignment (`kSsdFileAlign = 16384` remains valid on Linux since `16384 % 4096 == 0`). |
| `src/format/` (1,422 L) | `src/format/` | **Port** | Reuse `bundle_header.cpp`, `hash.cpp`, `json_meta.cpp` (add overflow-safe `range_within` on `json_meta`). Rewrite `bundle_mmap.mm` → pure C++20 `bundle_mmap.cpp`: wired slab loaded via `O_DIRECT` + `POSIX_FADV_DONTNEED` into `cudaMalloc`/pinned host-visible buffer; unwired slab `mmap(PROT_READ, MAP_PRIVATE)` + `madvise(MADV_RANDOM)`. |
| `src/metal/` (1,625 L) | `src/cuda/` | **Greenfield CUDA** | Replace Objective-C++ Metal 4 wrapper with `CudaDevice`, `CudaStream`, `CudaGraphPool`, `MemoryArena`, `/proc/meminfo` OOM guard, and `CollectiveBackend`. |
| `src/kernels/` + `shaders/` | `src/kernels/` + `src/models/*/kernels/` | **Greenfield CUDA/PTX/CUTLASS** | Translate every Metal kernel math contract 1:1 into `sm_121a` CUDA/PTX/CUTLASS kernels (`nvfp4`, `mxfp8`, `fp8_b128`, `p12`, `exl3`, `WHT-Q4`, Gated DeltaNet, Hyper-Connections, QSA, Mode B sampler, HeadScreen). |
| `src/models/inkling2/` + `qwen4/` | `src/models/inkling2/` + `qwen4/` | **Port Host + CUDA Graphs** | Reuse config, weight metadata indexing, state codecs, DSpark/DFlash2/MTP controllers, and monomorphic layer loops; replace Metal dispatch encoding with `CudaStream` + `CudaGraphPool` capture/replay. |
| `src/main_serve.cpp`, `src/main_bench.cpp` | `src/main_serve.cpp`, `src/main_bench.cpp` | **Port + Cleanup** | Remove duplicate DFlash2 discovery in `main_serve.cpp` (delegate to `Inkling2Backend`); branch on `kTensorUnwired` in `main_bench.cpp` bounds check; add `microbench` subcommand for GB10 bandwidth/TC roofline measurement. |

---

## 3. CMake & CUDA `sm_121a` Build System

### 3.1 Compiler & Architecture Handling (`cmake/CudaBlackwell.cmake`)
Probe on `spark1` (`fleetq #15958`, `#15959`) confirmed:
- `nvcc` 13.0.88 accepts both `-arch=sm_121a` (architecture-accelerated features, primary for GB10) and `-arch=sm_121f`, plus `sm_120`, `sm_100`, `sm_90`.
- CMake 3.28.3 on Ubuntu 24.04 may not recognize `121a-real` via older `CMAKE_CUDA_ARCHITECTURES` presets cleanly across all generators, so `cmake/CudaBlackwell.cmake`:
  1. Verifies CUDA toolkit `>= 13.0` (`12.8+` minimum for `sm_120`, `13.0+` required for `sm_121a`).
  2. Sets `CMAKE_CUDA_ARCHITECTURES` to `OFF` (or explicitly injects `-gencode=arch=compute_121a,code=sm_121a` when `STATOR_CUDA_ARCHS` defaults to `"121a"`, while supporting `"121a;120a;100a;90a"` for fat binaries).
  3. Compiles host C++20 with `-O3 -Wall -Wextra -Wno-unused-parameter` (Release) and CUDA device code with `-std=c++20 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter`.
  4. When `-DSTATOR_WERROR=ON` is set, adds `-Werror` to C++ and `-Werror=all-warnings -Xcompiler=-Werror` to `nvcc` (0 warnings gate).

### 3.2 Strict vs Fast-Math Compilation Split
Enforced automatically by filename in `cmake/StatorModules.cmake` (`set_source_files_properties`):
- **MMA / Prefill / Screen (`*_mma.cu`, `*_prefill.cu`, `*_screen.cu`):** compiled with `-lineinfo` and optional `--use_fast_math` **only** where the math contract permits fast approximations (CUTLASS Tensor Core GEMMs, prefill FlashAttention, FP8 HeadScreen).
- **IEEE-Strict (`*_exact.cu`, and all other `.cu` files):** compiled **without** `--use_fast_math` (`--ftz=false --prec-div=true --prec-sqrt=true --fmad=true` explicit). Covers all `R=1..8` decode/verify GEMVs, Gated DeltaNet recurrence & replay, conv1d, RMSNorm / `(1 + w)` / RMSNormGated, Hyper-Connections, MoE router, and Mode B sampler.

### 3.3 Dependencies (`cmake/StatorDeps.cmake`)
Because `spark1` lacks apt packages for CUTLASS, `simdjson`, `llhttp`, `fmt`, and NCCL (`fleetq #15958`), CMake uses `find_package` with `FetchContent` fallback (pinned git tags/commits cached under `build/_deps` or a shared local mirror):
- **CUTLASS (`v3.8+` / `v4.x` with SM120/SM121 block-scaled MMA headers)** — header-only interface target `stator::CUTLASS`.
- **cuBLAS / cuBLASLt** — linked from CUDA Toolkit (`CUDA::cublas`, `CUDA::cublasLt`) for fallback BF16/FP8 dense prefill comparison and `stator-bench` baselines.
- **`simdjson`, `llhttp`, `fmt`** — `FetchContent` static libraries (keeping the runtime self-contained with zero dynamic system package drift).
- **NCCL (`STATOR_ENABLE_NCCL=OFF` in M1/M2, `ON` in M3)** — `find_package(NCCL)` or `FetchContent`/tarball build when building `TP=2`.
- **Parallelism guard:** `CMakePresets.json` / `scripts/build_spark.sh` exports `CMAKE_BUILD_PARALLEL_LEVEL=4` and `NVCC_THREADS=1` to cap peak compile RAM at `~32 GB` (`4 × ~8 GB` per `nvcc`/`cicc` job).

---

## 4. CUDA Runtime, Unified Memory & CUDA Graph Architecture (`src/cuda/`)

### 4.1 Device Properties & `/proc/meminfo` OOM Guard
`spark1` `libcudart.so` probe (`fleetq #15959`) established GB10's exact memory-model flags:
- `integrated = 1`, `unifiedAddressing = 1`, `managedMemory = 1`, `concurrentManagedAccess = 1`
- `pageableMemoryAccess = 1`, **`pageableMemoryAccessUsesHostPageTables = 1`** (hardware ATS/HMM shared page tables!)
- `hostRegisterSupported = 1`, `clusterLaunch = 1`

Because CPU and GPU share the same `121 GiB` physical LPDDR5X pool and Linux swaps instead of immediately OOM-killing (`16 GiB` `/swap.img`), `src/cuda/oom_guard.cpp` implements:
1. Live parsing of `/proc/meminfo` (`MemAvailable`, `SwapFree`) + checking `earlyoom` status at startup (`10 GiB` OS floor if `earlyoom` active, `15 GiB` otherwise).
2. `OomGuard::check_budget(requested_bytes)` called before every weight load, KV slab allocation, and scratch arena creation — failing cleanly with `ErrorCode::OutOfMemory` instead of pushing `MemAvailable` below the OS floor.
3. Explicit CLI budget flag `--kv-budget-gb` (auto-capped to `MemAvailable - weights - arena - os_floor`) so KV allocation can never starve the host.

### 4.2 Zero-Double-Buffering Weight & Unwired Slab Loading
Unlike discrete PCIe GPUs (where weights are read into host RAM and `cudaMemcpy`ed to VRAM), GB10 shares one memory pool:
- **Wired Slab (`data_offset..+data_bytes`):** Opened with `O_DIRECT` + `posix_fadvise(POSIX_FADV_DONTNEED)`. Read in `16 MiB` aligned chunks via an `O_DIRECT` bounce buffer directly into `cudaMallocManaged(..., cudaMemAttachGlobal)` or `cudaMalloc` (with `cudaMemAdviseSetPreferredLocation` / `cudaMemAdviseSetAccessedBy` on GB10) and `posix_fadvise(POSIX_FADV_DONTNEED)` after read. Peak transient overhead is just one `16 MiB` bounce buffer — **zero duplicate page-cache copy**.
  - *(Note: On `integrated=1` with `pageableMemoryAccessUsesHostPageTables=1`, M1 `stator-bench` will verify whether `cudaMalloc` vs `cudaMallocManaged` vs `cudaHostAlloc(cudaHostAllocMapped)` gives identical L2 cacheability and GEMV bandwidth on GB10.)*
- **Unwired Slab (`unwired_data_offset..+unwired_bytes`, e.g., Qwen4 `19.074 GiB` PLE table):** Opened on a **second fd without `O_DIRECT`**, mapped read-only with `mmap(PROT_READ, MAP_PRIVATE)` + `madvise(MADV_RANDOM)`. Hot 3-gram rows stay resident in the Linux page cache; cold pages are reclaimable under memory pressure. For each decode/prefill step, CPU threads gather the `8 × R` active N-gram rows into a small pinned staging ring (`TokenPleStaging`, `< 1 MiB`) asynchronously overlapped or immediately before Layer 1, so CUDA kernels never fault inside a tight tensor loop.
- **Unwired / Hard-Capped Paged KV Pool:** Uses CUDA Virtual Memory Management (`cuMemAddressReserve` + `cuMemCreate` + `cuMemMap` in `64 MiB` physical chunks) so up to `1M` context virtual address space is reserved at startup (`0` physical pages touched until pages are allocated), while physical chunk backing grows on demand strictly capped by `--kv-budget-gb`.

### 4.3 `CudaGraphPool` (Eliminating Host Launch Overhead)
Inkling-2-Mini runs 48 looped visits (`~250–450` kernel launches/step); Qwen4 runs 40 layers + MTP (`~300–400` launches/step). On GB10 (`~2.5–12 ms` per decode step), ungraphed `cudaLaunchKernel` overhead (`~3–6 µs` × 350 ≈ `1.1–2.1 ms`) would waste `15–40%` of step time.

`CudaGraphPool` eliminates this completely:
1. **Graph Key:** `(StepKind {Decode, Verify, Draft}, uint16_t R, uint16_t batch_bucket, uint8_t spec_mode, uint8_t flags)`.
   - Decode: `R = 1`, `B ∈ {1, 2, 4, 8, 16}`.
   - Verify: `R ∈ {2..8}` (plus `R = 12` for Inkling tree verify), `B = 1` or bucketed batch.
2. **Device-Indirection Contract (Zero Recapture):**
   - Every captured kernel reads dynamic per-step state (`token_ids`, `positions`, `seq_lens`, `page_tables`, `kv_block_counts`, `gdn_ping_pong_idx`, `rng_seeds`, `spec_masks`, `output_slot`) from **fixed device addresses** (`StepControlBlock` struct in device/mapped memory).
   - Before calling `cudaGraphLaunch(exec, stream)`, the scheduler performs a single tiny `cudaMemcpyAsync` (`<= 4 KiB`) into `StepControlBlock`.
   - Captured kernels never capture host integers that vary with `pos` or `seq_len`!
3. **Attention Split-K Grid Stability:** Paged attention decode launches a fixed maximum split-K grid (`S` blocks per head) and each CTA reads `active_seq_len` from `StepControlBlock` and exits immediately if its KV tile is out of range — keeping the graph topology invariant from `pos = 1` to `pos = 1,048,576`.
4. **Lock-Free Streaming Feedback (`TokenFeedbackSlot`):** The final sampler kernel inside the captured graph writes `{token_ids[0..7], num_emitted, eos_flag}` to a `64 B`-aligned pinned host-mapped ring (`cudaHostAllocMapped`) and signals a lightweight `cudaEvent_t` (or atomic sequence counter). The HTTP/SSE server thread polls or awaits the event with zero blocking `cudaStreamSynchronize` stalls.

### 4.4 Arch-Capability Dispatch & `TP=2` `CollectiveBackend`
- `ArchTier` enum (`Sm121a`, `Sm120a`, `Sm100a`, `Sm90a`, `Generic`) detected via `cudaDeviceGetAttribute` (`major`/`minor`).
- `CollectiveBackend` (`include/stator/collective.hpp`):
  - `all_reduce_bf16(void* buf, size_t count, cudaStream_t stream)`
  - `all_gather_bf16(...)`, `broadcast(...)`
  - `NullCollective` (no-op, compiled in M1/M2); `NcclCollective` (M3 `TP=2` over `spark1,spark2`'s 4× active ConnectX-7 RoCE HCAs `rocep1s0f0`, `rocep1s0f1`, `roceP2p1s0f0`, `roceP2p1s0f1`).

---

## 5. Bundle Format (`STATOR01` + `DYNAMO01`) & Multi-Model Contracts

### 5.1 Binary Format (`include/stator/format.hpp`)
- **Magic:** Accepts both `DYNAMO01` (v1/v2 bundles produced by `/opt/code/dynamo` or `/opt/code/inkling-2-mini-dynamo` tools) and `STATOR01` (`format_version = 1` or `2`).
- **Frozen Layouts:** `DynamoHeader` / `StatorHeader` (`4096 B`) and `TensorDesc` (`256 B`) remain byte-identical (`static_assert(sizeof)` + `static_assert(offsetof)`).
- **CUDA-Specific `TensorLayoutFlags` additions (claim reserved bits `4..7`):**
  - `kLayoutCutlassNvfp4ScaleSwizzle = 1u << 4`: Block-16 `E4M3` scales pre-permuted into CUTLASS `Sm120`/`Sm121` `SfAtom` (`128×4` interleaved tile layout) for zero-overhead `mma.sync.kind::mxf4nvf4.block_scale` prefill GEMMs.
  - `kLayoutFp8Block128ColMajorScale = 1u << 5`: `weight_scale_inv` packed for coalesced K-block tile loading in `sm_121a` `FP8_Block128` MoE kernels.
- **Unwired Slab Flag:** `kTensorUnwired` (`tensor_flags & (1u << 0)`) places Qwen4's `19.074 GiB` PLE n-gram table in the unwired slab (`unwired_data_offset .. +unwired_data_bytes`) mapped via page-cached `mmap(MADV_RANDOM)`.

### 5.2 Public Multi-Model Interfaces (`include/stator/`)
Carries over the exact zero-hot-path-overhead design of `/opt/code/dynamo`:
- `ModelFamily` (`Unknown = 0`, `Inkling2 = 1`, `Qwen4 = 2`)
- `ModelBackend`: `family()`, `family_name()`, `defaults()`, `kv_geometry_spec()`, `create_engine()`, `create_tokenizer()`, `create_chat_template()`, `create_reasoning_parser()`
- `ModelRegistry`: `peek_bundle()` (`pread` 4096 B header + overflow-safe `json_meta` read), `find()` (exhaustive `switch`), `resolve()`
- `Engine`: `start()`, `stop()`, `is_ready()`, `submit()`, `eval_prompt_logprobs()`, `set_runtime_ab_flags()`, `metrics_snapshot()`, `slots_status()`, `server_info()`, `family()`
- `KVGeometrySpec` & `RecurrentStateCodec`: parameterizes paged full-attention KV slabs (`Inkling2`: 8 full visits, `Hk=8, Dh=128`; `Qwen4`: 10 (+1 MTP) layers, `Hk=2, Dh=256`, QSA `index_key_dim=128, ratio=4`) and opaque sectioned snapshots (`.ips` / `.idt` v2 with `stator` family-salted BLAKE3 build fingerprint).

---

## 6. Blackwell `SM121` Kernel Library (`src/kernels/` & `src/models/*/kernels/`)

### 6.1 Hardware Execution Profile of `SM121` (`NVIDIA GB10`)
Verified via `fleetq #15959`:
- **48 SMs**, `1536` max threads/SM (`48` warps/SM), `24` max blocks/SM
- **100 KiB** (`102,400 B`) SMEM/SM (`101,376 B` opt-in/block), **24 MiB** L2 cache
- **Warp-level Tensor Cores (no `tcgen05`/TMEM):**
  - `mma.sync.aligned.kind::mxf4nvf4.block_scale` (NVFP4 `e2m1` + `e4m3` block-16 scales, `m16n8k64`)
  - `mma.sync.aligned.kind::mxf8f6f4` / `m16n8k32` (FP8 `e4m3` → `f32`)
  - `mma.sync.aligned.m16n8k16` (BF16 → `f32`)
  - PTX hardware conversion: `cvt.rn.f16x2.e2m1x2` / `cvt.rn.bf16x2.e4m3x2` (on `sm_120a`/`sm_121a`) alongside exact bit-unpack fallbacks.

### 6.2 Kernel Tiers by Regime (`M` = active rows per step)
1. **Decode & Verify (`R = 1..8`, `B = 1..16`, Memory-Bandwidth Bound):**
   - **Barrier-free vectorized warp-specialized SIMT GEMVs:** `int4` (`16 B`) coalesced loads across K, warp-level `__shfl_xor_sync` deterministic tree reductions, zero SMEM staging where unnecessary, and L2 persistence (`cudaStreamSetAttribute` / `cudaAccessPropertyPersisting` pinning dense hot weights / router / `hc` / `embed` inside GB10's `24 MiB` L2).
   - **Strict Rows-Exact Invariant (`strict_rows_exact = true`):** Fixed K-partition per row and fixed reduction order independent of `R` and `pos0`, guaranteeing row `t` of `R=2..8` is bit-identical to `R=1` at `pos0 + t`.
   - **Union MoE (`ink_moe_verify_union` / `qw4_moe_verify_union`):** Deduplicates active `(expert_id)` across `R` verify tokens (or `B` batch rows) into an expert-to-token CSR list so each routed expert weight matrix is streamed from LPDDR5X **once** across all tokens that select it.
   - **FP8 `HeadScreen` (`C_cap = 64`):** Exact 1-row greedy `lm_head` filter using per-row FP8 + rigorous L2 error bound (`max_logit - 2*err*norm_x`) to prune `95%+` of vocabulary rows from BF16/P12 `lm_head` reads (`1.017 GB` → `< 50 MB` on Qwen4!).
2. **Prefill & Large Batch (`M >= 16`, Compute / Tensor-Core Bound):**
   - **CUTLASS/CuTe `sm_121a` Block-Scaled NVFP4 (`gemm_nvfp4_mma.cu`):** Uses `mma.sync.aligned.kind::mxf4nvf4.block_scale` with online `fouroversix_mae` or per-16 dynamic activation scaling (or W4A16 BF16 Tensor Core fallback where contract requires exact W4A16).
   - **CUTLASS/CuTe `sm_121a` `FP8_Block128` Grouped MoE & Dense (`gemm_fp8_mma.cu`):** Applies 128×128 `weight_scale_inv` in the FP32 accumulator epilogue (`scale_inv[n/128, k/128]`), never folding into BF16/FP16 tiles.
   - **BF16 Tensor Core Dense (`gemm_bf16_mma.cu`):** Tile-pipelined `m16n8k16` / CUTLASS `sm_121a` BF16→FP32 GEMMs (plus cuBLASLt option for verification/A-B).
3. **Attention & Sequence Mixers:**
   - **Paged FlashAttention (`attn_paged_exact.cu`, `attn_prefill.cu`):** Supports both `Dh=128` (Inkling2: 40 SWA `W=1024` w/ K/V short conv + 8 Full w/ `τ(pos)` log-scale + learnable sink logit) and `Dh=256` (Qwen4: 10 Full Gated Attention `H=16, Hk=2`, partial mRoPE-64, sigmoid gate, QSA `budget=2048` sparse top-k mask). Supports BF16 KV and WHT-128 Q4/Q8 KV (`Inkling2`).
   - **Qwen4 Gated DeltaNet:**
     - Decode/Verify (`R=1..8`): IEEE-strict recurrent rule over `[32, 128, 128]` FP32 state per layer (`60 MiB` total across 30 layers) with **commit-by-replay** (`gdn_state[2]` ping-pong + `5.8 MiB` input tape) so rejected spec tokens roll back in `O(1)` with `0`-bit diff.
     - Prefill (`T > 8`): Chunk-64 WY-representation scan using Tensor Core `m16n8k16` intra/inter-chunk products accumulated in FP32.
   - **Qwen4 4-Stream Hyper-Connections (`hc=4, lowrank=256`):** Fused `hc_read` (grouped `(1+w)` RMSNorm + low-rank read/inj) and fused `hc_write` inside sublayer output epilogues.

---

## 7. Verification Gates & Mandatory Property-Testing Harness

### 7.1 Multi-Gate Verification Pipeline
1. **G0 (Per-Kernel FP32/FP64 Oracle & Bitwise Rows-Exact, `ctest`):**
   - `R=1..8` bitwise rows-exact across dense GEMVs, MoE union kernels, attention decode, Gated DeltaNet, Hyper-Connections, norms, and samplers.
   - Exact ULP / rounding contracts: NVFP4 `(amax * 2688.0f / denom) / 2688.0f`, `(1.0f + float(w))` FP32 norms, `RMSNormGated` 3-round sigmoid contract, Inkling `30 * tanh(x / 30)` softcap, QSA `t = 2050/2051` sparse indexer boundary, and Qwen4 64-token chunk-grid resume.
2. **G1 (Determinism & `T=0` Spec Parity):**
   - `stator-bench golden-dump` repeated `>= 3×` per tier is 100% bit-identical.
   - `T=0` spec **off == on** (`0`-bit diff) for Inkling (`DSpark` / `DFlash2`) and Qwen4 (`mtp.layers.0`).
   - Synthetic tiny-model forward parity (`tools/eval/qwen4_tiny.py` & `inkling2_tiny.py`).
3. **G2 / G3 & `KL21` Gates:**
   - Full-model golden logits vs HF PyTorch reference (`short <= 4e-3`, `long <= 6e-3`, `32K <= 8e-3`, `256K <= 1e-2`).
   - `KL21` teacher-forced `prompt_logprobs` vs reference matching or beating Dynamo `v0.18.0` (`p12 <= 0.006295`, `turbo-v5 <= 0.008687`, `exl3 <= 0.053865`).
4. **Mode B Exact Rejection Sampling (`T > 0`):**
   - Philox4x32-10 PRNG + residual `norm(max(0, p - q))` statistical chi-squared / KS-test gate verifying spec on == spec off output distributions.

### 7.2 Mandatory Property-Test Harness (`tests/property/` & `tools/tests/`)
Per project policy, **every bug discovered and fixed must add a property test** before merge:
- **C++/CUDA (`tests/property/prop_runner.hpp`):** Lightweight header-only property framework with `--seed <u64>` deterministic PRNG (`SplitMix64` + `Xoshiro256++`), configurable trial count (`--trials 1000`), automatic input shrinking on failure, and `ctest` registration (`label=property`).
  - Core invariant properties active from M1:
    - `prop_format_roundtrip`: arbitrary valid/corrupt `STATOR01`/`DYNAMO01` headers & overflowed offsets never crash or bypass bounds checks.
    - `prop_oom_guard_never_breaches_floor`: randomized allocation sequences against mocked `/proc/meminfo` never allow cumulative wired+KV allocation past `MemAvailable - os_floor`.
    - `prop_rows_exact_equivalence`: randomized `R ∈ [1..8]` activations/weights/indices satisfy `output_R[t] == output_1(pos0 + t)` bit-for-bit.
    - `prop_kv_radix_rollback`: randomized `open_verify`/`commit_open`/`truncate` and 64-token chunk-grid prefix resumes match cold execution bit-for-bit.
    - `prop_mode_b_zero_bias`: randomized draft/target distributions `(q, p)` satisfy exact marginal distribution `P(X = x) == p[x]` under Monte Carlo + exact analytic expectation.
- **Python (`tools/tests/`):** `pytest` + `hypothesis` strategies for NVFP4/FP8/P12/PLE packing roundtrips, scale ULP bounds, and cutlass swizzle permutations.
