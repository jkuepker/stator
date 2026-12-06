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

## 5. Phased Delivery Roadmap (Approved: Option B — `Qwen4-35B-A3B-FP8` First)

### Milestone 1 (`v0.1.0`) — Core CUDA Runtime + `Qwen4-35B-A3B-FP8` Bit-Verified MVP
1. **Build & Core Runtime:** `CMakeLists.txt`, `cmake/{CudaBlackwell,StatorDeps,StatorModules}.cmake`, `src/cuda/` (`CudaDevice`, `CudaStream`, `MemoryArena`, `/proc/meminfo` `OomGuard`, `CudaGraphPool`), `src/format/` (`STATOR01` + `DYNAMO01` + `O_DIRECT` + unwired `mmap(MADV_RANDOM)`), `src/cache/`, `src/tokenizer/` (Qwen4 BPE + ChatML + XML parser), `src/server/`, `src/models/registry.cpp`.
2. **GB10 Roofline Microbench (`stator-bench microbench`):** Measure actual LPDDR5X GEMV BW (`cudaMalloc` vs `cudaMallocManaged`) and SM121 cuBLASLt BF16/FP8 TFLOPS on `spark1`.
3. **Qwen4 Forward + IEEE-Strict Blackwell Kernels:** `128×128` `FP8_Block128` decode GEMV, BF16 dense GEMV, Gated DeltaNet recurrent + commit-by-replay ping-pong state, 4-stream Hyper-Connections + `(1+w)` FP32 norms, unwired `10M` N-gram PLE + CPU staging gather, `Dh=256` Full Gated Attn + partial mRoPE-64 + Sparse QSA Indexer (`budget=2048`), and Mode B sampler.
4. **Verification & Baseline Sweep:** Build `-DSTATOR_WERROR=ON` (0 warnings), pass `ctest` (`common`, `property`, `qwen4`), pass G0 209-check oracle + G1 (`qwen4_tiny.py` + `golden-dump` 3× bit-exact) + G2 (`hf-short-top20`), run initial `localeval` sweep on `spark1` (using `--takes-down` and restoring `missioncntrl-guidance` before release), update `README.md` chart/table, and tag `v0.1.0`.

### Milestone 2 (`v0.2.0`) — `sm_121a` Tensor Core Prefill + CUDA Graphs + FP8 `HeadScreen` + Built-in `mtp.layers.0`
1. **Blackwell Prefill Kernels (`*_mma.cu`, `*_prefill.cu`):** cuBLASLt / CUTLASS `sm_121a` BF16 dense prefill, grouped `FP8_Block128` MoE prefill (FP32 epilogue scales), chunk-64 WY Gated DeltaNet prefill, and tiled FlashAttention `Dh=256` prefill.
2. **Full CUDA Graph Decode & `HeadScreen`:** `cudaGraphExec_t` decode (`R=1`) and verify (`R=2..8`) capture via `StepControlBlock` device-indirection, `24 MiB` L2 persisting hints, union-MoE across verify rows, and greedy 1-row FP8 `HeadScreen` (`C_cap=64`, cutting `lm_head` reads `1.017 GB → < 50 MB`).
3. **Built-in `mtp.layers.0` Speculative Decoding:** `--spec mtp` (`K=1..3`) with GDN commit-by-replay (`0`-bit-diff `T=0` `off == mtp`) and Mode B `T>0` rejection sampling.
4. **Verification & Sweep:** Pass G0/G1/G2/KL21 + `localeval` (`speed` + `GSM8K-25`), update `README.md` chart/table, and tag `v0.2.0`.

### Milestone 3 (`v0.3.0+`) — Continuous Batching (`c=4/c=16`), Long Context, Qwen4 NVFP4 Repack & Future Inkling2 / `TP=2`
1. **Continuous Batching (`c=4 / c=16`) & Long Context (`32K–256K`):** Batched union-MoE, batched GDN/QSA, `O_DIRECT` SSD prefix cache (`64`-token chunk-grid bitwise resume).
2. **Qwen4 NVFP4 Repack (`tools/packers/qwen4/requant_nvfp4.py`):** Calibrated NVFP4 for dense GDN/attn + `lm_head` + routed experts (`~20.5 GiB` wired, breaking the `5.64 GB/tok` wall) + native `sm_121a` `NVFP4` (`mma.sync.kind::mxf4nvf4.block_scale` + exact `R=1..8` SIMT GEMV) + `KL21` / `GSM8K` verification + `README.md` chart/table + tag `v0.3.0`.
3. **Follow-on (`v0.4.0+`):** Bring up `Inkling-2-Mini` (`DFlash2` + `WHT-Q4`) and `2× DGX Spark TP=2` (`spark1,spark2` over 4× ConnectX-7 RoCE).
