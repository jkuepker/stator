# DGX Spark (`GB10` / `SM121`) Roofline Analysis & Stator Roadmap

- **Date:** `2026-12-05`
- **Status:** Phase 0 proposal — **awaiting user approval**.
- **Probe Evidence:** `fleetq #15958`, `#15959`, `#15960` on `spark1` (`spark-4e77`), `fleetq status` on `spark1` + `spark2` (`spark-fa00`).

---

## 1. Live `spark1` Environment & Hardware Probe (`fleetq #15958`–`#15960`)

| Subsystem | Observed Value (`2026-12-05`) | Impact on `stator` |
|---|---|---|
| **Host / OS** | `spark-4e77`, Ubuntu 24.04.5 LTS, `Linux 6.17.0-1032-nvidia` (`aarch64`) | ARM64 native C++20; no x86 intrinsics. |
| **CPU** | 20 cores (10× Cortex-X925 + 10× Cortex-A725), 1 NUMA node | Fast host scheduling + CPU PLE gather + `O_DIRECT` SSD workers. |
| **GPU** | `NVIDIA GB10`, Compute Cap **`12.1`** (`sm_121a`), Driver `580.178.04` | Blackwell SM121 warp-level MMA (`mma.sync`), **no `tcgen05`/TMEM**. |
| **SM / Cache Props** | `48` SMs, `1536` threads/SM, `24` blocks/SM, `100 KiB` SMEM/SM (`99 KiB` opt-in/block), `65,536` regs/SM, **`24 MiB` L2 cache**, `clusterLaunch=1` | `24 MiB` L2 holds hot router/norm/HC weights; CTA cluster launch supported. |
| **Clocks / Bus** | `2,418 MHz` nominal boost (`3,003 MHz` max SM clock), `8,533 MHz` LPDDR5X × `256-bit` bus = **`273.06 GB/s` peak** | Strongly memory-bandwidth-bound on decode; massive TC compute on prefill. |
| **Unified Memory** | `121 GiB` RAM (`44 GiB` used, `77 GiB` avail), `16 GiB` swap, **`earlyoom: active`**, `integrated=1`, `managedMemory=1`, `concurrentManagedAccess=1`, `pageableMemoryAccessUsesHostPageTables=1` | Hardware-coherent shared page tables (ATS/HMM). Must stay `>= 10 GiB` free OS headroom to avoid swap hang. |
| **Standing Services** | `spark1-vllm` (`missioncntrl-guidance`: `flight, guidance, capcom`, **34 GB**); `spark2-vllm` (`retro`, **38 GB**) | Small models coexist cleanly; full Qwen4 FP8 + large KV or `TP=2` requires `--takes-down`. |
| **CUDA & Tooling** | CUDA `13.0.88` (`/usr/local/cuda-13.0`), `libcublas-dev-13-0` (`13.1.1.3-1`), `nvcc` verified for `sm_121a` & `sm_121f`, `cmake 3.28.3`, `ninja 1.13.2`, `g++ 13.3.0`, `clang++ 18.1.3`, `python3 3.12.3`, `uv 0.12.3` | Modern C++20 + CUDA 13.0 ready; CMake `FetchContent` supplies missing CUTLASS, `simdjson`, `llhttp`, `fmt`, and M3 NCCL. |
| **Storage** | Local NVMe `/`: `3.7T` (`3.3T` used, **`198 GB` free — 95% full!**); NFS `/mnt/models`: `18T` (`15T` free) | Keep raw HF weights & large dumps on `/mnt/models`; keep active local bundles minimal. |
| **Interconnect (`TP=2`)** | **4 active RoCE HCAs** (`rocep1s0f0`, `rocep1s0f1`, `roceP2p1s0f0`, `roceP2p1s0f1`) on `10.100.15{2,3,4,5}.1/24` | Multi-NIC ConnectX-7 RoCE fabric ready for M3 `TP=2` across `spark1,spark2`. |

---

## 2. GB10 (`SM121`) Compute, Bandwidth & Ridge-Point Roofline

### 2.1 Memory Bandwidth vs Tensor Core Peak
*Note: `273.06 GB/s` is derived from hardware bus props (`8533 MHz × 256 bits / 8`). Practical sustained GEMV bandwidth on GB10 has been observed around `~221–245 GB/s` (e.g., `unanimis 6980df69` measured ~221 GB/s on Ripple-65B); exact `stator-bench microbench` numbers (`cudaMalloc` vs `cudaMallocManaged` vs L2 persisting) will be measured in Milestone 1. Tensor Core peaks below are theoretical calculations for 48 SM121 SMs (same per-SM Tensor Core throughput ratio as Blackwell SM120) at `2,418 MHz` nominal / `3,003 MHz` peak boost, subject to power-limit throttling and M1 microbench verification.*

| Precision / Unit | Peak @ `2,418 MHz` (Nominal) | Peak @ `3,003 MHz` (Max Boost) | Arithmetic Ridge Point (`FLOPs/Byte` vs `273 GB/s`) |
|---|---:|---:|---:|
| **LPDDR5X Bandwidth** | **`273.06 GB/s` peak** (`~221–245 GB/s` sustained) | **`273.06 GB/s` peak** | `1.0` |
| **FP32 SIMT** | `~29.7 TFLOPS` | `~36.9 TFLOPS` | `~109` |
| **BF16 Tensor Core (FP32 acc)** | `~59.4 TFLOPS` | `~73.8 TFLOPS` | `~218` |
| **FP8 `e4m3` Tensor Core (FP32 acc)** | `~119 TFLOPS` | `~148 TFLOPS` | `~436` |
| **NVFP4 `e2m1` Tensor Core (FP32 acc, dense)** | `~475 TFLOPS` | `~590 TFLOPS` | `~1,740` |

### 2.2 Core Architectural Implications
1. **Single-stream & small-batch decode (`B=1..16`, `R=1..8`) is 100% bandwidth-bound:**
   - Operational intensity for `R=1` GEMV is `~2 FLOPs/weight` (`0.5–4.0 FLOPs/byte` depending on dtype) — **100–500× below the Tensor Core ridge points**.
   - Even at `R=8` speculative verify or `B=16` continuous batching (`OI ≈ 8–32 FLOPs/byte`), dense projections and MoE experts remain bandwidth-bound (`OI < 218`), EXCEPT when `M >= 64` or when a single expert is shared across many tokens (`prefill`).
   - Therefore, **decode speed on GB10 is governed strictly by:**
     1. **Bytes read per committed token** (NVFP4/EXL3 weights, quantizing dense + `lm_head` or pruning via FP8 `HeadScreen`, union-MoE expert deduplication).
     2. **Speculative acceptance length** (`DFlash2` / `DSpark` / `MTP` amortizing dense & shared weight reads across `3–5` accepted tokens per step).
     3. **Zero host launch overhead (`cudaGraphExec_t`)** so `~350–450` kernel launches don't burn `1–2 ms/step`.
2. **Prefill (`T = 512..32K`) transitions across the ridge points:**
   - Dense BF16 projections hit the BF16 ridge at `M ≈ 109–218` tokens (`T=512+` chunked prefill saturates BF16/FP8 Tensor Cores).
   - Native Blackwell **NVFP4 (`mma.sync.kind::mxf4nvf4.block_scale`)** and **FP8 (`mxf8f6f4`)** Tensor Cores offer `4×–8×` more TFLOPS than BF16, directly accelerating MoE prefill (`M_expert ≈ T * 8 / 128` or `T * 8 / 256`) and dense NVFP4 prefill once `T >= 1024`.

---

## 3. 121 GiB Unified Memory Budgets & OOM-Safe Operating Envelopes

GB10 shares `121 GiB` across Linux OS, `spark1-vllm` (`34 GiB`), GPU weights, KV cache, and compiler processes.
**Hard Safety Rule:** `Wired Weights + Unwired Active Pages + KV Pool + Standing Services + 10 GiB OS Floor <= 121 GiB`.

### 3.1 Build-Time Memory Budget (`spark1`, `earlyoom: active`)
| Activity | Standing (`spark1-vllm`) | Peak Build/Test RAM | OS Floor | Total | Fits Safely? |
|---|---:|---:|---:|---:|---|
| CMake + Ninja `-j4` (`MAX_JOBS=4`, ~8 GB/nvcc) | `34 GiB` | `~32 GiB` | `10 GiB` | **`76 GiB / 121 GiB`** | **YES (`~45 GiB` margin)** |
| `ctest` unit/property suite (no large LLM loaded) | `34 GiB` | `< 4 GiB` | `10 GiB` | **`48 GiB / 121 GiB`** | **YES (`~73 GiB` margin)** |

### 3.2 Inference Memory Budgets (Coexistence vs `--takes-down`)
| Model & Tier | Context / KV | Wired Weights + State | KV + Unwired Active | Total `stator` | + `spark1-vllm` (34 GiB) + 10 GiB OS | Verdict (`121 GiB` cap) |
|---|---|---:|---:|---:|---:|---|
| **Inkling2 `exl3` (2.5 bpw)** | `64K` BF16 (`32 KiB/t`) | `9.2 GiB` | `2.0 GiB` | `11.2 GiB` | `55.2 GiB` | **Coexists cleanly** |
| **Inkling2 `turbo-v5` (NVFP4)** | `64K` BF16 (`32 KiB/t`) | `15.3 GiB` | `2.0 GiB` | `17.3 GiB` | `61.3 GiB` | **Coexists cleanly** |
| **Inkling2 `turbo-v5` (NVFP4)** | `1M` WHT-Q4 (`~9.1 KiB/t`) | `15.3 GiB` | `~9.1 GiB` | `24.4 GiB` | `68.4 GiB` | **Coexists cleanly** |
| **Inkling2 `p12` (Lossless)** | `64K` BF16 | `18.3 GiB` | `2.0 GiB` | `20.3 GiB` | `64.3 GiB` | **Coexists cleanly** |
| **Qwen4-35B-A3B-FP8** | `32K` BF16 (`20.6 KiB/t`) | `36.3 GiB` *(w/ MTP+GDN)* | `0.64 GiB` + `≤19.1 GiB` PLE | `37–56 GiB` | `81–100 GiB` | **Tight!** Reclaimable PLE fits short runs; **use `--takes-down` for `>=64K` / sweeps** |
| **Qwen4-35B-A3B-FP8** | `1M` BF16 (`20.6 KiB/t`) | `36.3 GiB` | `20.7 GiB` + `19.1 GiB` PLE | `~76.1 GiB` | `120.1 GiB` (**OOM!**) | **`--takes-down` MANDATORY** (`76.1 + 10 = 86.1 <= 121`) |
| **Qwen4 NVFP4 Repack (M3)** | `64K` BF16 | `~20.5 GiB` | `1.3 GiB` + `≤19.1 GiB` PLE | `~22–41 GiB` | `~66–85 GiB` | **Coexists cleanly** (`<=64K`) |
| **Qwen4 FP8 `TP=2` (`spark1,2`)** | `1M` BF16 (`10.3 KiB/t/rank`) | `~18.5 GiB/rank` | `~10.4 GiB` + `≤19.1 GiB` PLE | `~29–48 GiB/rank` | N/A (`--takes-down` both) | **Plenty of headroom (`>70 GiB` free/box)** |

### 3.3 Disk Headroom Plan (`198 GB` Free on `spark1 /` vs `15 TB` Free on `/mnt/models`)
- Raw HuggingFace checkpoints (`Qwen4-35B-A3B-FP8` `60 GB`, `Inkling-2-Mini` `~20–50 GB`) MUST live on `/mnt/models` NFS (`15 TB` free), never duplicated onto `/`!
- Keep only 1–2 active packed `.stator` / `.dynamo` bundles on local NVMe (`~16–56 GB`) when benchmarking `O_DIRECT` / SSD prefix-cache speed; clean up unused bundles before packing new tiers so `/` stays `>= 100 GB` free.

---

## 4. Model-by-Model Bandwidth & Throughput Roofline

### 4.1 Prior GB10 Fleet Baselines (`unanimis`)
- **35B NVFP4 (`intarsiaml` / `vLLM` / `SGLang`, `68ceee33`):** `~74 tok/s` plain single-stream decode on `spark1` (`vLLM` ~66–68 tok/s).
- **MiniCPM-V 35B-A3B / Qwen3.6-35B-A3B (`503487e3`, `spark2` vLLM):**
  - Experts-only NVFP4 with BF16 dense (`4.26 GB/tok`): **`38.9 tok/s`**.
  - FP8 attention + NVFP4 `lm_head` (`2.37 GB/tok`): **`78 tok/s`**.
  - NVFP4 `linear_attn` + `self_attn` + `lm_head`: **`102.5 tok/s`** at 1K (`~92–93 tok/s` at 16K).
- **Ling-3.0-flash (`82289f70`, `spark1` SGLang):** `37.3 -> 54.5 tok/s` on GSM8K via Humming MoE + FP8 `lm_head` + MTP (`accept len 2.76`), while `c=16` hit `153.3 tok/s`.

### 4.2 `Inkling-2-Mini` Projected GB10 Roofline (`245 GB/s` sustained / `273 GB/s` peak)
*Note: Projections are analytical bandwidth ceilings (`sustained_bw / active_bytes_per_tok`) minus `~8–15%` kernel/launch/draft overhead; actual numbers will be measured with `localeval` in M1/M3.*

| Tier | Active `GB/tok` (`R=1` Plain) | Plain `R=1` Ceiling (`245 GB/s`) | Projected Plain `c=1` | Projected `DFlash2` (`K=7`, `~3.5–4.0` acc/step) | Projected `c=16` Agg |
|---|---:|---:|---:|---:|---:|
| **`p12` (Lossless)** | `4.61` (`4.39` HeadScreen) | `53–56 tok/s` | `~45–50 tok/s` | `~95–125 tok/s` | `~210–250 tok/s` |
| **`turbo-v5` (NVFP4)** | `3.00` (`2.82` HeadScreen) | `82–87 tok/s` | `~70–78 tok/s` | **`~135–175 tok/s`** | **`~270–330 tok/s`** |
| **`exl3` (2.5 bpw)** | `~2.15` | `~114 tok/s` | `~95–105 tok/s` | **`~165–205 tok/s`** | **`~310–380 tok/s`** |

### 4.3 `Qwen4-35B-A3B-FP8` Projected GB10 Roofline
From `2026-12-04-qwen4-math-contracts.md` §1.6, batch-1 `R=1` weight reads total **`5.637 GB/tok`**:
- GDN BF16 (`30` layers): `2.021 GB` (`35.9%`)
- `lm_head` BF16 (`248K × 2048`): `1.017 GB` (`18.0%`) — **drops to `< 50 MB` greedy via FP8 `HeadScreen`**
- Routed FP8 experts (`40 × 8`): `1.007 GB` (`17.9%`)
- Hyper-Connections BF16 (`80` sites + mixer): `0.685 GB` (`12.2%`)
- Full Attn + QSA BF16 (`10` layers): `0.571 GB` (`10.1%`)
- Shared experts + router BF16: `0.294 GB` (`5.2%`)
- PLE dense BF16: `0.042 GB` (`0.7%`)
- Built-in `mtp.layers.0` draft step: `~1.15 GB` (`~0.13 GB` without `lm_head` if HeadScreen/shortlist applied!)

| Configuration | Active `GB/tok` | `R=1` BW Ceiling (`245 GB/s`) | Projected Plain `c=1` | Projected w/ `mtp.layers.0` | Projected `TP=2` (`spark1,spark2`) |
|---|---:|---:|---:|---:|---|
| **Stock FP8 (exact BF16 dense/head)** | `5.64 GB` | `43.4 tok/s` | `~36–40 tok/s` | `~50–65 tok/s` | `~65–80 tok/s` plain / `~90–115` MTP |
| **Stock FP8 + Greedy `HeadScreen`** | `~4.67 GB` | `52.5 tok/s` | `~44–48 tok/s` | `~60–78 tok/s` | `~80–95 tok/s` plain / `~110–140` MTP |
| **M3 Qwen4 NVFP4 Dense + Head + Experts** | `~2.2–2.4 GB` | `~102–111 tok/s` | `~85–98 tok/s` | **`~130–170 tok/s`** | **`~160–240+ tok/s`** |

**Key takeaway:** Just as observed in `unanimis 503487e3`, Qwen4-35B-A3B-FP8 is `70%+` dense BF16 traffic on decode (`GDN + lm_head + HC + FullAttn`). In M2 we deliver **exact stock FP8** with `HeadScreen`, CUDA Graphs, and `mtp.layers.0` (`~50–78 tok/s`); in M3, quantizing dense + `lm_head` + experts to native Blackwell NVFP4 + `TP=2` breaks the single-Spark bandwidth wall by `2×–4×`.

---

## 5. Phased Delivery Roadmap

### Milestone 1 (`v0.1.0`) — Core CUDA Runtime + `Inkling-2-Mini` NVFP4/BF16 MVP
*(Default Milestone 1 target because math contracts, golden logits, `16.2 GB` `turbo-v5` / `19.4 GB` `p12` bundles, and `localeval` baselines already exist — and `17–20 GB` coexists cleanly alongside `spark1-vllm`. Alternatively, Qwen4-35B-A3B-FP8 can go first if preferred.)*
1. **Build & Core Runtime:** `CMakeLists.txt`, `cmake/{CudaBlackwell,StatorDeps,StatorModules}.cmake`, `src/cuda/` (`CudaDevice`, `CudaStream`, `MemoryArena`, `/proc/meminfo` `OomGuard`, initial `CudaGraphPool`), `src/format/` (`STATOR01` + `DYNAMO01` + `O_DIRECT`), `src/cache/`, `src/tokenizer/`, `src/server/`, `src/models/registry.cpp`.
2. **GB10 Roofline Microbench (`stator-bench microbench`):** Measure actual LPDDR5X GEMV BW (`cudaMalloc` vs `cudaMallocManaged` vs L2 persistence) and SM121 BF16/FP8/NVFP4 Tensor Core TFLOPS on `spark1`.
3. **Inkling2 Forward + Native Blackwell Kernels:** Port `InklingEngine` (`src/models/inkling2/`), implement `gemv_nvfp4_exact.cu`, `gemv_bf16_p12_exact.cu`, `gemm_nvfp4_mma.cu` / `gemm_bf16_mma.cu`, `attn_paged_exact.cu` (`Dh=128` BF16 SWA+Full), `norms_exact.cu`, `sampler_exact.cu`, `head_screen.cu`.
4. **Verification & Baseline Sweep:** Build with `-DSTATOR_WERROR=ON` (0 warnings), pass `ctest` (`common`, `property`, `inkling2`), pass `T=0` determinism + `KL21` (`<= 0.0087` `turbo-v5`, `<= 0.0063` `p12`), and run first `localeval` sweep on `spark1` (`fleetq`).

### Milestone 2 (`v0.2.0`) — `Qwen4-35B-A3B-FP8` MVP + Built-in `mtp.layers.0`
1. **Qwen4 Host & Tokenizer:** Qwen4 BPE (`tokenizer.json` + `tiktoken`), ChatML templates, `<think>`/`<tool_call>` parsers, `qwen4_state_codec.cpp` (64-token chunk-grid resume + `gdn_state[2]` ping-pong + 5.8 MiB replay tape).
2. **Qwen4 Blackwell Kernels:** `128×128` `FP8_Block128` SIMT decode GEMV & CUTLASS `sm_121a` prefill GEMM, Gated DeltaNet recurrent + chunk-64 WY prefill + `RMSNormGated` sigmoid, 4-stream Hyper-Connections + `(1+w)` FP32 norms, unwired `mmap(MADV_RANDOM)` `10M` N-gram PLE + CPU staging gather, `Dh=256` Full Gated Attn + partial mRoPE-64 + Sparse QSA Indexer (`budget=2048`), and `mtp.layers.0` spec decoding (`0`-bit-diff `T=0`).
3. **Verification & Sweep:** G0/G1 (`qwen4_tiny.py` + `off == mtp` 0-bit diff), G2/KL21 vs HF BF16-activation eager, and official `localeval` `speed` + `GSM8K` sweeps on `spark1`.

### Milestone 3 (`v0.3.0+`) — Full CUDA Graphs, Continuous Batching, `1M` Ctx, NVFP4 Qwen4 & `TP=2`
1. **Full CUDA Graph Capture & Continuous Batching (`c=4 / c=16`):** Capture full `Decode` and `Verify` (`R=1..8`, `R=12` tree) graphs with device-indirection `StepControlBlock` across both families.
2. **Inkling Spec & 1M Context:** `DFlash2` + `DSpark` + tree verify (`0`-bit `T=0`, Mode B `T>0`), `EXL3` kernels, `WHT-Q4` KV cache, and `1M` context verification (`Inkling2` & `Qwen4`).
3. **Qwen4 NVFP4 Repack (`tools/packers/qwen4/requant_nvfp4.py`):** Calibrated NVFP4 for dense GDN/attn + `lm_head` + routed experts (`~20.5 GiB` wired, targeting `2×+` GB10 decode).
4. **2× DGX Spark `TP=2` (`spark1,spark2`):** Enable `STATOR_ENABLE_NCCL=ON` (`NcclCollective` over 4× ConnectX-7 RoCE HCAs), sharded column/row-parallel MoE/Attn/GDN, and multi-box `fleetq --host spark1,spark2` `localeval` sweeps.
