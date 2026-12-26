# Muse-Glimmer-1.5 Maximum Prefill & Decode Optimization Plan (Local-Model Execution)

**Date:** 2026-12-25  
**Repo:** `/opt/code/stator` (`main @ cada739`, post-Wave G11)  
**Target Platform:** `2× DGX Spark GB10 TP=2` (`spark1` + `spark2`, `sm_121a`, 121 GiB unified LPDDR5X, measured read-only BW ceiling `228.6 GB/s`, 4-HCA ConnectX-7 RoCEv2)  
**Baseline (Wave G10 verified, before Wave G11 live TP=2 measurement):**
- **Prefill (`localeval speed`):** `1K 3,024` | `4K 3,583` | `8K 3,724` | `16K 3,724` | `32K 3,577 tok/s` (`9.31 s` TTFT @ 32K) — **~94 TFLOPS/rank** vs GB10 native `mxf4nvf4` FP4 ceiling (`~250+ TFLOPS`).
- **Decode (BetterBench greedy `TP=2`):** `81.65–89.80 tok/s` (mean `86.4 tok/s`, `wtok/upd 4.28–4.63`, `gap p50 54.0 ms`, `GPU BUSY 99.84%`, GSM8K `49/50 = 0.980`).
- **Wave G11 (already merged @ `cada739`, GB10 microbench-verified, awaiting live `TP=2` run):** verify quantizer `rows_zero/pad32/256x3` (`1.54×–1.86×`), last-layer `final_norm` head quant fusion, DFlash side-0 conv+quant fusion (`1.28×–1.36×`), and RoCE BF16 `ST_ROCE_BF16_STAGE_MAX_CTAS=4` + combine preload (`325.7 → 290.4 µs` loopback).

---

## 1. Projected Targets (Hardware-Grounded)

| Workload | Wave G10 Verified | Wave G11 (Landed) | Wave G12–G14 Target | Primary Drivers |
|---|---:|---:|---:|---|
| **Prefill `4K–16K`** | `3,583–3,724 tok/s` | `~3,750 tok/s` | **`5,200–6,500+ tok/s`** (`+40–75%`) | Multi-k-tile `mxf4` GEMM (`kGKt=2/4`), fused `qkvg` + fused `gate_up_swiglu`, `chunk=4096`, FP8 prefill AR, fast `ex2.approx` GQA prefill attn |
| **Prefill `32K` (TTFT)** | `3,577 tok/s` (`9.31 s`) | `~3,600 tok/s` | **`5,000–6,000 tok/s` (`~5.5–6.5 s`)** | Same + hardware `ex2.approx` & fused `attn_gate` in `mg_prefill_gqa_attn` |
| **Decode (`TP=2` mean)** | `86.4 tok/s` (`81.7–89.8`) | `~88–91 tok/s` | **`100–115+ tok/s`** (`+16–33%`) | Drafter `conv1_norm+quant` + `T=2 cfg` fix + drafter compression (`EXL3` 2.5–3 bpw) + entropy-adaptive `R=16/32` & sharper suffix/tree acceptance |
| **Quality / Parity** | GSM8K `0.980`, `T=0` exact (`tree_attn_mma=0`) | Unchanged | **Zero target accuracy regression** (`GSM8K >= 0.96`, `KL21` / `T=0` exact maintained) | Target weights remain exact `NVFP4_G16`; all risky wins gated by `STATOR_NO_MG_G12..14_*=1` |

---

## 2. Local-Model Execution Architecture (Zero Cloud-Quota Burn for Coding/Review)

### 2.1 Fleet Local Model Roster (`fleet_models` live 2026-12-25)

| Profile (`local.json`) | Endpoint | Model | Host / Role | Assigned Responsibilities |
|---|---|---|---|---|
| `coder` | `http://spark-fa00:8000/v1` | `qwen4-35b-a3b` (`128K` ctx) | `spark2` (`coder`) | Primary implementation worker: C++20/CUDA kernels, host wiring, unit + property tests in isolated `.worktrees/<lane>/` |
| `architect` | `http://spark-4e77:8000/v1` | `muse-glimmer-1.5-30b` (`64K` ctx) | `spark1` (`architect, reviewer`) | Primary cross-model code reviewer & math/ISA auditor (distinct family from `qwen4`: reviews PTX `sm_121a`, IEEE-strict rounding, alignment, OOM/fault safety) |
| `pm` | `http://tatooine:8080/v1` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`64K` ctx) | `tatooine` (2× R9700, `pm`) | 3rd-family architectural second opinion, spec/edge-case reviewer, and **always-on worker during Spark `fleetq` benchmark windows** |
| `router` | `http://bespin:8020/v1` | `mlx-community/Qwen3.5-9B-MLX-4bit` | `bespin` (`router`) | Fast build/test/`cuobjdump`/`nsys` log parsing, triage, and `STATE.md` / benchmark table formatting (zero Spark GPU usage) |

### 2.2 Phase-Separated `fleetq` Scheduling (Preventing Spark Contention & OOM)

Because `spark1-architect` (34 GB on `spark1`) and `spark2-coder` (64 GB on `spark2`) share the same GPUs used for `stator` builds and `TP=2` benchmarks:
1. **Design / Code / Review Phase:** Keep `spark1-architect` and `spark2-coder` serving; run `coder` and `architect` + `pm` via `model-delegate` (`--provider local --model <profile>`) on disjoint `.worktrees/<lane>/` branches. No heavy `fleetq` GPU jobs run concurrently.
2. **Build & Unit/Property Test Phase:** Queue `fleetq run --host spark1 --load cpu --mem 24 --expect 15` (fits inside `spark1`'s `82 GB` free RAM alongside `spark1-architect` with `earlyoom` active; `-j4 -DSTATOR_WERROR=ON`). Run short GPU `ctest -R "mg_|collective_roce"` only when `spark1-architect` has `in_flight == 0` under a `fleetq` GPU slot.
3. **Live `TP=2` Benchmark & Parity Phase:** Queue **one** multi-host `fleetq` job (`fleetq run --host spark1,spark2 --quiet gpu,cpu --mem spark1=50,spark2=50 --takes-down architect,coder --expect 25 --each ...`), using `tatooine` (`pm`) and `bespin` (`router`) for live log parsing/analysis while Sparks benchmark exclusively. Restore `spark1-architect` and `spark2-coder` before releasing.

---

## 3. Phased Implementation Roadmap

### Phase 0: Local-Model Wiring & Wave G11 Live `TP=2` Baseline (Day 1, ~1 hr)
**Goal:** Enable seamless `model-delegate --provider local` routing and establish the exact post-Wave-G11 `TP=2` prefill + decode baseline (closing the remaining Wave G11 live parity item).

1. **Create `~/.config/hybrid-swarm/local.json`** with profiles `coder`, `architect`, `pm`, `router` pointing to the 4 live fleet URLs above, plus an isolated worktree edit runner (`edit_cmd` wrapper) if desired for `model-delegate --mode edit`. Verify with:
   ```bash
   /Users/josef/.gemini/config/plugins/hybrid-swarm/skills/model-delegate/scripts/run.sh --check --provider local --json
   ```
2. **Sync & build `main @ cada739` on `spark2`** (matching `spark1`) via `fleetq --host spark2 --load cpu --mem 24 --expect 15`.
3. **Run live `TP=2` Wave G11 verification (single `fleetq --host spark1,spark2` job):**
   - `prop_collective_roce --bench-tp2 --res-norm` over real 4-HCA ConnectX-7 RoCEv2 for `STATOR_ROCE_BF16_STAGE_MAX_CTAS in {4, 6, 8, 13, 48}` (verify `cap=4` wins on real NICs, not just loopback).
   - `T=0` greedy parity check (3 prompts × 128 tok): Wave G11 defaults ON vs `STATOR_NO_MG_G11_*=1 STATOR_NO_ROCE_G11_STAGE_CAP=1`, and `--spec off` vs `--spec on` (with `STATOR_NO_MG_TREE_ATTN_MMA=1`).
   - Paired BetterBench (`--passes 10` or `20`) + `localeval speed` (`1K–32K` prefill) + 1-chunk prefill profiler breakdown (`nsys` or `cudaEvent` per-block timing across `qkvg`, `attn`, `o_proj`, `ar_attn`, `gate_up`, `swiglu`, `down`, `ar_ffn`).

---

### Phase 1 (Wave G12): Maximum Prefill Speedup (`3,724 → 5,500–6,500+ tok/s`)

Prefill currently runs at only ~`94 TFLOPS/rank` (`3,724 tok/s`) because of 5 concrete bottlenecks identified in `mg_graph.cpp`, `mg_prefill_mxf4.cu`, `mg_prefill_attn.cu`, and `collective_roce_exact.cu`. Split into **3 strictly disjoint parallel local-model lanes**:

#### Lane P1 (`mg-prefill-gemm` — Owner: `coder` on `spark2`, Reviewer: `architect` on `spark1`)
- **Files:** `src/models/muse_glimmer/kernels/mg_prefill_mxf4.{hpp,cu}`, `tests/muse_glimmer/test_mg_prefill_mxf4.cu`, `tests/property/prop_mg_prefill_mxf4.cpp`
- **Optimizations:**
  1. **Multi-k-tile `cp.async` staging (`kGKt = 2` / `K = 128` per stage) in `mg_nvfp4_mxf4_gemm_kernel`:** Currently `mg_nvfp4_mxf4_gemm_kernel` takes 1 CTA barrier (`__syncthreads()`) every `k=64` (104 barriers for `D=6656`, 156 for `Il=9984`). Staging 2 k-tiles (`128` elements) per ring stage cuts barriers in half, doubles `cp.async` flight distance, and allows `ldmatrix` + `mma.sync` interleaving across k-tiles (same principle as Wave G9c `CGKT=4` in `mg_verify_mxf4`).
  2. **Fused multi-segment `mg_nvfp4_prefill_mxf4_qkvg`:** Currently `prefill_attn_block` launches 4 separate GEMMs (`q`, `k`, `v`, `gate`), where `k` (`N=128`) and `v` (`N=128`) have only **1 N-tile (`8 CTAs` on 48 SMs = 83% SMs idle)**! Merging `q | k | v | gate` into one multi-segment launch eliminates 312 launches/chunk, saturates all 48 SMs, and keeps quantized `ax` hot in L2 across all 4 outputs.
  3. **Fused `mg_nvfp4_prefill_mxf4_gate_up_swiglu`:** Currently `prefill_mlp_block` runs separate `mlp_gate` + `mlp_up` GEMMs writing `2 × [1024, 9984]` BF16 (`40 MB/layer × 2 mb × 52 = 4.16 GB/chunk`!) and then reads both back in `mg_swiglu_mxf4_quant_rows`. Fusing `gate + up + SwiGLU` into one GEMM epilogue eliminates `2.08 GB/chunk` of BF16 DRAM traffic, halves `am` activation reads, and eliminates half the MLP GEMM launches.
- **Rollback flags:** `STATOR_NO_MG_G12_PREFILL_GK2=1`, `STATOR_NO_MG_G12_PREFILL_QKVG=1`, `STATOR_NO_MG_G12_PREFILL_GATE_UP=1`.
- **Expected gain:** **`+25–35%` prefill throughput** (`~120–150 ms` saved per 2048-token chunk).

#### Lane P2 (`mg-prefill-attn` — Owner: `coder` on `spark2`, Reviewer: `pm` on `tatooine`)
- **Files:** `src/models/muse_glimmer/kernels/mg_prefill_attn.{hpp,cu}` (add `mg_prefill_attn_mma.cu` or split fast-math kernel cleanly per CMake `*_prefill.cu` / `*_mma.cu` rule!), `tests/muse_glimmer/test_mg_prefill_attn.cu`, `tests/property/prop_mg_prefill_attn.cpp`
- **Optimizations:**
  1. **Hardware `ex2.approx.ftz.f32` (`__exp2f`) fast-math GQA prefill attention kernel (`mg_prefill_gqa_attn_mma`):** `mg_prefill_attn.cu` is currently compiled IEEE-strict using software libdevice `exp2f` (4–6× slower than SM121 MUFU `ex2.approx`). Moving the fast-math GQA prefill kernel into a `*_mma.cu` TU (keeping IEEE-strict `mg_prefill_attn.cu` intact for `strict_rows_exact` and rollback!) unlocks full MUFU softmax throughput, especially at `8K–32K+` context.
  2. **Fuse `attn_gate` (`sigmoid(g) * attn`) directly into `mg_prefill_gqa_attn_mma` epilogue** (matching `mg_swa_attn_tree_mma` / `mg_full_attn_tree_mma`!): eliminates `104` `[1024, 2048]` BF16 `at` + `g` round-trips per 2048-token chunk.
- **Rollback flags:** `STATOR_NO_MG_G12_PREFILL_ATTN_FAST=1`, `STATOR_NO_MG_G12_PREFILL_ATTN_GATE_FUSE=1`.
- **Expected gain:** **`+8–15%` at `16K–32K` context** (larger at `64K–128K`).

#### Lane P3 (`mg-prefill-pipeline` — Owner: `coder` on `spark2`, Reviewer: `architect` on `spark1`)
- **Files:** `src/models/muse_glimmer/mg_graph.cpp`, `src/models/muse_glimmer/mg_backend.cpp`, `src/cuda/collective_roce_exact.cu` (coordinated after Lane P1/P2 interfaces freeze)
- **Optimizations:**
  1. **Adaptive `prefill_chunk = 4096` (`mb = 2048`) for long prompts (`>= 4096` tokens):** With `prefill_overlap=1` and `chunk=2048`, each microbatch is `M=1024`, streaming the `7.08 GB` target weights **twice** per 2048 tokens (`+31 ms` wasted weight BW). Raising `chunk=4096` (`mb=2048`) when free memory allows halves weight reloads per token and doubles GEMM arithmetic intensity (`M=2048` saturates `BM=128` tiles cleanly).
  2. **FP8 E4M3 wire AllReduce for prefill microbatches (`R >= 512`, `>= 6.8 MB`):** Unlike tiny `R=32` decode (`426 KB`, latency-bound where FP8 lost), `R=1024..2048` prefill AllReduces move `13.6–27.2 MB` per collective (`2.83 GB` per 2048 tokens = `~142 ms` wire time at `20 GB/s`!). Quantizing the prefill AllReduce payload to group-128 FP8 cuts wire traffic **50%** (`2.83 → 1.42 GB`, saving `~60–70 ms/2048 tok` when RoCE is exposed) and stays hidden behind compute on the `aux` stream! Verify zero GSM8K/KL21 degradation (and gate behind `STATOR_NO_MG_G12_PREFILL_FP8_AR=1`).
  3. **Wire Lanes P1 + P2 (`prefill_qkvg`, `prefill_gate_up_swiglu`, `prefill_attn_mma + gate`) into `enqueue_prefill` / `enqueue_prefill_overlap`.**
- **Expected gain:** **`+10–15%` prefill throughput** on top of P1+P2.

---

### Phase 2 (Wave G13): Low-Risk Decode Kernel & Drafter Polish (`~90 → 94–97 tok/s`)

Low-risk, 0-bit-exact (or drafter-only) wins that require zero weight repacking:

#### Lane D1 (`mg-dflash-fuse2` — Owner: `coder` on `spark2`, Reviewer: `architect` on `spark1`)
- **Files:** `src/models/muse_glimmer/kernels/mg_dflash_fused_exact.{hpp,cu}`, `src/models/muse_glimmer/kernels/mg_dflash_mxf4.{hpp,cu}`, `src/models/muse_glimmer/mg_dflash.cpp`, `tests/property/prop_mg_dflash_mxf4.cpp`
- **Optimizations:**
  1. **Recalibrate `mg_df_mxf4_auto_cfg` for `T=2` on GB10 (immediate free win from `#20751` data!):** `#20751` already measured `cfg 1` beating `auto=2` on `q|k|v` (`0.2957 vs 0.3125 ms`, `+5.7%`) and `o_proj` (`0.2029 vs 0.2096 ms`, `+3.3%`) at `T=2`! Updating `auto_cfg` for `n_cols <= 6656` at `T=2` (validated by sweep on `spark1`) is an instant drop-in gain.
  2. **Fuse DFlash `conv1_rmsnorm` + `mg_df_mxf4_quant` (`mg_df_conv1_rmsnorm_mxf4_quant`):** Eliminates **10 more** standalone `mg_df_mxf4_quant_kernel` launches + 10 `[16, 6656]` BF16 DRAM reads per step (5 attn `conv1_norm → m_kpq`, 4 MLP `conv1_norm → next a_kpq`, 1 final `conv1_norm → lm_head_top16`, still writing `nout` for side-0 conv / `sel_proj`). 100% bitwise identical to `conv1_norm` + `mg_df_mxf4_quant`.
  3. **Test `STATOR_MG_DF_MXF4_TERMS=1` vs `2` on 20-pass BetterBench:** Check whether `T=1` body + `T=2` head preserves acceptance while cutting drafter activation bandwidth/compute.
- **Rollback flags:** `STATOR_NO_MG_G13_DF_CONV1_QUANT=1`, `STATOR_NO_MG_G13_DF_T2_CFG=1`.
- **Expected gain:** **`~0.4–0.8 ms/step` (`+1–2 tok/s`)**, zero accuracy risk.

#### Lane D2 (`mg-tree-spec-opt` — Owner: `coder` on `spark2`, Reviewer: `pm` on `tatooine`)
- **Files:** `src/models/muse_glimmer/mg_tree_spec.{hpp,cpp}`, `src/models/muse_glimmer/mg_graph.cpp`, `tests/property/prop_mg_tree_spec.cpp`
- **Optimizations:**
  1. **Entropy-adaptive verify tree size (`R=16` vs `R=32`) + sharper `adaptive_tree32` calibration:**
     - Currently every non-suffix verify step runs `R=32` (`BM=32` CTA ring, `~54 ms`). When the drafter's top-1 chain confidence is very high (high cumulative `p_1`, low branch entropy), verifying a tight `R=16` tree (`BM=16` warp ring, `16` attention rows, half the RoCE payload: `213 KB` instead of `426 KB` → **`~4–6 ms` faster step!**) captures nearly the same `wtok/upd` at lower step latency.
     - Conversely, on low-confidence `prose`/`chat`/`reasoning` steps (`3.44–3.68 wtok/upd`), tune `adaptive_tree32`'s branch-depth vs width allocation and suffix-graft priority using offline trace replay on BetterBench logs (using `router` / `pm` to analyze acceptance curves across categories!).
  2. **Tuned suffix-bypass gate + extended `chain64` on high-repeat domains:** Audit `kSuffixStrongMinMatch` / `kSuffixStrongMinCont` and `suffix_max_k` (`48 → 63`) on `summarization`/`file_edit`/`code`/`json` to maximize complete `7.2 ms` DFlash-2 skips where acceptance stays `>= 55%`.
- **Rollback flags:** `STATOR_NO_MG_G13_ADAPTIVE_R16=1`, `STATOR_NO_MG_G13_TREE_TUNING=1`.
- **Expected gain:** **`+4–10 tok/s`** (`+5–12%` from higher `wtok/upd / step_ms`, zero target quality change).

---

### Phase 3 (Wave G14): Structural Decode Breakthrough (`95 → 105–120+ tok/s`)

Once kernel/systems overhead is near the physical `51–52 ms` wall, the **only remaining multi-millisecond lever without degrading target accuracy** is shrinking the **`1.18 GB/step` (`~7.2 ms/step`) DFlash-2 drafter**!

#### Lane D3 (`mg-dflash-exl3` — Owner: `coder` on `spark2`, Reviewers: `architect` + `pm`)
- **Concept:** Keep the **52-layer target model + target `lm_head` 100% untouched `NVFP4_G16`** (preserving `98%` GSM8K and exact verification), and compress ONLY the **DFlash-2 drafter** (`5` layers + `fc` + drafter-side `lm_head` copy):
  - **2.5–3.0 bpw `EXL3` (or `Q3`/`Q2` block-quant) for drafter weights (`719 MB → ~400 MB`) + drafter `lm_head` (`378 MB → ~190 MB`, `2.25–2.5 bpw`)!**
  - Total drafter bytes drop from **`1,179 MB → ~620 MB` (`-560 MB/step`)**, cutting drafter wall time from **`~7.2 ms → ~4.5–4.8 ms`** (**`-2.4 to -2.7 ms/step` = `+4.5–5.5%` decode tok/s across ALL categories**, even low-acceptance `prose`/`chat`/`reasoning`!).
  - **Offline tooling (`tools/packers/muse_glimmer/`):** Quantize drafter tensors + draft-only `lm_head` offline into an optional `.stator` drafter bundle (zero Python in `stator-serve`!).
  - **Acceptance gate:** Must retain `>= 97%` of NVFP4 drafter `wtok/upd` on 20-pass BetterBench (net gain verified by paired A-B-B-A `tok/s`).
- **Rollback flag:** `--dflash-prec nvfp4` (existing CLI selector) / `STATOR_NO_MG_G14_DF_EXL3=1`.

---

## 4. Verification & Safety Gates (Every Wave, Non-Negotiable)

1. **ISA & Memory Safety (`spark1` via `fleetq`):**
   - `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTATOR_WERROR=ON && cmake --build build -j4` → **0 host / 0 `nvcc` warnings**.
   - `./scripts/check_kernel_prefixes.sh` → **OK**.
   - `cuobjdump -sass` → **`tcgen05_count=0`**; `cuobjdump --dump-resource-usage` → **`STACK:0 LOCAL:0`** on every `mg_*` and `st_roce_*` kernel.
   - `earlyoom` active + `free -g` polled on first launch (abort if avail `< 10 GB`).
2. **Correctness & Property Tests:**
   - Every new kernel/optimization ships with deterministic-seed randomized property tests under `tests/property/` (shapes, alignment, NaN/Inf/-0/subnormal, fault injection, `localSizeBytes == 0`).
   - `ctest --output-on-failure -R "mg_|collective_roce"` **100% PASS** with defaults ON and with rollback flags OFF.
   - Live `TP=2` **`T=0` greedy parity** (`--spec off` vs `--spec on` with `tree_attn_mma=0`, and wave flags ON vs OFF) + **GSM8K `n=50` >= `0.96`** (`48+/50`).
3. **Benchmarking Discipline (`localeval` + BetterBench):**
   - All speed claims use `/opt/code/deepeval` (`uv run localeval speed ...`) and paired **A-B-B-A** BetterBench (`--passes 20` to control `±4 tok/s` cold-nonce acceptance variance), logging `nvidia-smi` clocks/power/temp and recording results in `STATE.md` and `unanimis`.
   - Any experiment that regresses or yields `< 1%` net gain after complexity cost is reverted and recorded under **Reverted Losers** in `STATE.md`.

---

## 5. Immediate Execution Order

1. **Phase 0 (Now):** Create `~/.config/hybrid-swarm/local.json`, verify all 4 local models (`coder`, `architect`, `pm`, `router`), rebuild `spark2 @ cada739`, and run the Wave G11 live `TP=2` RoCE cap sweep + `T=0` parity + BetterBench + prefill profiler baseline.
2. **Phase 1 (Wave G12 — Biggest Absolute Gain):** Dispatch Lanes **P1** (`mxf4` prefill `kGKt=2` + `qkvg` + `gate_up_swiglu`) and **P2** (`mg_prefill_gqa_attn_mma` fast `ex2` + fused gate) in parallel via `spark2-coder` with `spark1-architect` & `tatooine-pm` cross-review, followed by **P3** (`chunk=4096` + prefill FP8 AR). **Target: `3,724 → 5,500–6,500+ tok/s` prefill.**
3. **Phase 2 (Wave G13 — Fast Decode Wins):** Dispatch Lanes **D1** (`conv1_norm+quant` + `T=2` `auto_cfg`) and **D2** (entropy-adaptive `R=16/32` + suffix/tree tuning). **Target: `~94–102 tok/s` decode.**
4. **Phase 3 (Wave G14 — Drafter Compression):** Build offline 2.5–3 bpw `EXL3` drafter + draft `lm_head` bundle + native SM121 loader/GEMV path. **Target: `105–115+ tok/s` decode with zero target accuracy loss.**
