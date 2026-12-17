# Qwen4-35B-A3B SoloSpec Design, Runtime & Fleet Training Plan

- **Date:** `2026-12-16`
- **Status:** Proposal — **awaiting user approval** before creating `.worktrees/solospec-qwen4/` and launching implementation / training.
- **Target Model:** `Qwen/Qwen4-35B-A3B` (`FP8` and `NVFP4` `.stator` bundles; `TP=1` & `TP=2` on `spark1`/`spark2` GB10).
- **Schedule Strategy:** **Two-pass SoloSpec first** (matching NVIDIA's validated `Qwen3.6-35B-A3B` hybrid GDN+MoE recipe), with kernel and descriptor contracts natively supporting **One-pass SoloSpec** next (critical for `TP=2` RoCEv2 RTT amortization).
- **Reference:** NVlabs SoloSpec ([paper](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf), [repo](https://github.com/NVlabs/SoloSpec), [ModelOpt PR #3712](https://github.com/NVIDIA/Model-Optimizer/pull/3712) / [#3714](https://github.com/NVIDIA/Model-Optimizer/pull/3714)).

---

## 1. Goals, Non-Goals & Success Gates

### Goals
1. **Lossless self-speculation (`SpecMode::SoloSpec`) in `stator` for Qwen4-35B-A3B:**
   - Zero extra KV cache, zero separate draft backbone weights.
   - Strict **`G0` rows-exact** and **`G1` `T=0` 0-bit-diff parity** (`--spec off == --spec solospec`), plus exact unbiased **`T > 0` sample-and-match** using Philox4x32-10.
2. **Close Qwen4's cold-prompt / long-context (`4K–32K+`) acceptance gap:**
   - Current `v0.24.0` single-layer `mtp.layers.0` achieves `325–361 tok/s` raw on warm prompts but drops to `119–123 tok/s` HTTP on cold `4K–32K` prompts (`STATE.md`). SoloSpec targets **`AL >= 4.5–5.5` tokens/block** across `1K–32K+` cold and high-entropy prompts.
3. **Train a Qwen4-35B-A3B SoloSpec LoRA + LiteTree head on our fleet (`spark1`/`spark2`)** using `stator-serve` for exact target-matched greedy corpus generation and memory-safe online training under `fleetq`.
4. **Zero-conflict isolation:** All code lives in `.worktrees/solospec-qwen4/` (leaving in-flight `qwen4_dflash` changes on `main` untouched).

### Success Gates
| Gate | Metric | Target |
|---|---|---|
| **G0 / G1 Parity** | `T=0` `off == solospec` across `short`, `4K`, `32K`, forced rejection, stop-in-block | **0-bit diff (`100%` exact)** |
| **G1-B (`T>0`)** | Empirical marginal vs AR over `prop_solospec_verify` | Zero statistical bias (`p > 0.05` chi-squared) |
| **Build & Tests** | `-DSTATOR_WERROR=ON`, `check_kernel_prefixes.sh`, `ctest` + property tests | **0 warnings, 100% pass** |
| **Pilot Adapter (5K steps)** | Accepted length `AL` on `Coding` / `16K` cold prompts (`B=16`, `N=16`) | **`AL >= 4.0`** (`>= 1.25×` AR on `TP=1`) |
| **Full Adapter + LiteTree** | `localeval` (`1K / 4K / 32K` cold HTTP, `T=0` & `T=1`) + `GSM8K-50` | **`AL >= 5.0`**, beat `mtp` on cold `4K–32K`, `GSM8K` parity (`>= 0.96`) |

---

## 2. Qwen4-35B-A3B Geometry & LoRA Parameter / Memory Math

From `src/models/qwen4/qwen4_constants.hpp` and `qwen4_weights.cpp` (`D=2048`, `L=40`: `30` GDN + `10` Full Attn):

### 2.1 Adapted Projections (Matching NVIDIA's `Qwen3.6-35B-A3B` Recipe)
| Layer Type | Count | Adapted Projections | Shape `[N, K]` | Params per layer (`× r`) | Total (`× r`) |
|---|---:|---|---|---:|---:|
| **Full Attn** | `10` | `q_proj` (gated `2·Hq·Dh`) | `[8192, 2048]` | `10,240 r` | `102,400 r` |
| | | `k_proj` | `[512, 2048]` | `2,560 r` | `25,600 r` |
| | | `v_proj` | `[512, 2048]` | `2,560 r` | `25,600 r` |
| | | `o_proj` | `[2048, 4096]` | `6,144 r` | `61,440 r` |
| **GDN** | `30` | `in_proj_qkv` (`2·Hk·128 + Hv·128`) | `[8192, 2048]` | `10,240 r` | `307,200 r` |
| | | `in_proj_z` | `[4096, 2048]` | `6,144 r` | `184,320 r` |
| | | `out_proj` | `[2048, 4096]` | `6,144 r` | `184,320 r` |
| **Total** | **`40`** | **All Attn + GDN linears** | — | — | **`890,880 r`** |

*Frozen untouched:* Routed experts (`256 × 40`), shared experts, routers, 4-stream Hyper-Connections, Layer-1 `10M` PLE table, `embed_tokens`, `lm_head`, norms, GDN `conv1d`/`a`/`b`/`A_log`/`dt_bias`, QSA indexer.

| Configuration | Params | BF16 Footprint (`TP=1` / per-rank `TP=2`) | Use Case |
|---|---:|---:|---|
| **Full Attn+GDN `r=256`** | `228.1M` | `456 MiB` / `228 MiB` | **Pilot train & served default** |
| **Full Attn+GDN `r=512 → SVD 256`** | `456.1M → 228.1M` | `912 MiB` train / `456 MiB` serve | **Full-run recipe** (matches Qwen3.6) |
| **Full Attn+GDN `r=128` (SVD)** | `114.0M` | `228 MiB` / `114 MiB` | Low-overhead runtime ablation |
| **Out-proj only (`o` + `gdn.out`, `r=256`)** | `62.9M` | `126 MiB` / `63 MiB` | Fast-iteration sanity check |
| **LiteTree 2-gram head** (`D=2048, K=20, r=256, hid=256`) | `~2.6M` | `5.2 MiB` (F32 `10.4 MiB`) | Tree re-ranking (`+9–14%` AL) |

**Runtime LoRA vs Merged Draft Copy:**
We default to **runtime LoRA (`+ scale * B(A x)`)** rather than a second merged weight copy. On `Qwen4-35B-A3B`, runtime LoRA adds only `228–456 MiB` (`< 0.4%` of GB10 RAM), costs `0–3%` decode speed (SoloSpec Sec. 8.2), works natively with both `FP8` and `NVFP4` target bundles without duplicating gigabytes of base weights, and seamlessly supports **row-selective LoRA** for future one-pass execution.

---

## 3. Architecture & Math Contracts (`stator` Runtime)

### 3.1 Two-Pass Schedule (Architected for One-Pass)
Given committed prefix KV cache `C_<n`, committed GDN/conv/PLE state `S_<n`, and pending token `x_n` (previous block's bonus token):

1. **Draft Pass (`LoRA ON`, `B = 16` rows: `[x_n, x̃_1 .. x̃_{B-1}]`, lossy/fast allowed):**
   - **Soft-Token Prediction Carry (SoloSpec §3.3):** Row `0` embeds `x_n`. Rows `1..B-1` use shifted verifier top-`k` (`k=10`) soft embeddings `∑_{i=0}^{k-1} p_prev[j + a, i] · E[id_prev[j + a, i]]` where `a` is the previous step's committed token count; uncovered tail positions use `E[mask_id]` (`mask_id = 248077`, matching Qwen4's reserved mask token).
   - **Layer-1 N-gram PLE Contract (CRITICAL — must match training!):**
     - Row `0` (exact committed token `x_n`) runs exact PLE lookup using `(t_{n-2}, t_{n-1}, x_n)`.
     - Draft rows `1..B-1` **zero the PLE residual delta** (`ple_out[r] = 0`). This avoids discrete-hash mismatch on soft embeddings, eliminates unwired `mmap` CPU page-fault stalls during draft, and guarantees training/serving parity. *(Verify pass always runs exact discrete tree-ancestry PLE for every node.)*
   - **GDN Layers (`30` layers):** Read committed `state_base` (ping) and `conv_base` **read-only**; advance causally across the `B` draft rows in registers/scratch with **zero writes** to committed GDN or conv state.
   - **Full Attention Layers (`10` layers):** Causal over prefix `[0, kv_len)`, **fully bidirectional** within `[kv_len, kv_len + B)`. Draft keys/values write into transient tail slots `[kv_len, kv_len + B)` that the verify pass immediately overwrites (zero extra KV cache). At long context (`kv_len > 4096`), optional **draft-only sparse attention** attends `[sink tile (32)] ∪ [top-64 tiles × 32 from last verify] ∪ [last 2048 keys]`.
   - **Block-Shared MoE Routing (SoloSpec App. A.3, Eq. 9):** Instead of reading the `~40–55` union experts of `16` rows, pool router probabilities with depth weights `ν` (`0` for row `0`, decaying `10, 9, 8, ...` for draft rows `1..B-1`) plus reserves (top-2 of row `0`, top-2 of draft `1`, top-1 of drafts `2, 3`) to select **one shared set `S` of `K_e = 8` of `256` experts** for the entire draft block, mixing with `ρ̃_{i,e} ∝ ρ_{i,e}^{0.8}` (`e ∈ S`). Cuts draft MoE weight reads from `~5×` down to `1.0×` an AR step!
   - **Head:** Run NVFP4 `draft_head` / `HeadScreen` top-`K` (`K=20` with LiteTree, `K=8` without) on rows `0..B-1` to produce draft logits `q_j` and final hidden states `h_j`.

2. **Tree Construction (`N = 16` nodes, up to `32`):**
   - Without LiteTree: best-first expansion over marginal `log q_j` (top-8 per position).
   - With LiteTree (`2.6M` 2-gram head): compute parent-conditioned scores `S_j(c | s)` from `(q_j, q_{j-1}, h_j, E[x_s], E[c])`; at `T > 0`, apply the **Philox Gumbel-noise hedge** (`w = 0.5`) using the exact same keyed Philox4x32-10 Gumbel noise `G_v` that the verifier will draw, then build the `N`-node topological `TreePlan32`.

3. **Verify Pass (`LoRA OFF`, `N <= 32` rows, 100% IEEE-strict `*_exact.cu`):**
   - Exact unmodified base weights, exact discrete tree-ancestry PLE, exact tree-ancestry attention mask (`uint32_t anc_mask[32]`), exact native per-row top-8 MoE routing.
   - **GDN DFS Tree Verify (`R <= 32`):** Generalize `qwen4_tree_spec.hpp`'s DFS register scheduler from `R <= 8` (`2` scratch slots = `4 MiB`) to **`R <= 32` (`4` transient scratch slots = `8 MiB` shared across all 30 GDN layers)**, since `f(n) <= max(f(n-1), 1 + f(floor((n-1)/2)))` gives `f(32) = 4 <= 4` (`8 MiB << 60 MiB` budget).
   - **Exact Sample-and-Match Verdict (`qw4_solospec_verdict_exact`):**
     - `T = 0`: greedy `argmax` at each node; advance to matching child (lowest-id tie break); stop + emit bonus token on miss. Bit-identical to AR (`G1`).
     - `T > 0`: draw `v* = arg max_v [log p(v) + G_v]` (Philox4x32-10 keyed by `(seed, pos, token)` after `top_k`/`top_p`/`min_p` filtering); if `v*` matches a child, commit and descend; else emit `v*` as bonus token and stop. Unbiased exact target distribution.
     - Simultaneously write verifier top-`10` `(id, prob)` per tree node into device carry buffer for the next block's draft pass, and compact winning KV / commit GDN & conv states (`keep_node` zero-copy or replay `<= depth` rows).

### 3.2 `TP=2` Sharding & One-Pass Forward Compatibility
- **Zero extra RoCE AllReduces for Runtime LoRA:**
  - Column-parallel adapted projections (`q, k, v, qkv, z`): replicate `A [r, D]`, shard `B [N_local, r]` per rank -> local `y_local += B_local (A x)`.
  - Row-parallel adapted projections (`o, gdn.out`): shard `A [r, K_local]` per rank -> partial `t_local = A_local x_local`; AllReduce tiny `[B, r]` (`16 × 256 × 2 B = 8 KiB`) OR fold `B (A_local x_local)` directly into `y_partial` **before** the layer's existing `all_reduce_bf16_hc_write`! Folding `B (A_local x_local)` before the existing AllReduce adds **0 extra RoCE barriers** and only `2 × B × r × D` extra FLOPs (trivial on GB10)!
- **One-Pass Readiness (Phase 4 without kernel rewrites):**
  - Every LoRA kernel takes `(uint32_t lora_row_start, uint32_t lora_row_count)` (Two-pass: `0, B`; One-pass: `N_verify, B_draft`).
  - Attention kernel accepts a general per-row `uint64_t` visibility bitmask (handles `V` ancestry + `D` attending `V ∪ D` up to `64` rows).
  - GDN verify kernel supports an optional `draft_lane_start` that forks a read-only causal lane from `state_base` without mutating commit state.
  - **Why this matters for `TP=2`:** Two-pass adds a full 40-layer draft pass (`+80` RoCEv2 RTTs -> `~160` RTTs/block). One-pass brings it right back to `~80` RTTs/block, making it the decisive `TP=2` upgrade once two-pass validates acceptance length.

### 3.3 Public Contract & File Ownership (Worktree `.worktrees/solospec-qwen4/`)
- **`include/stator/types.hpp`** (minimal contract addition):
  - Add `SpecMode::SoloSpec = 6`.
  - Add `SoloSpec` config fields to `SpecConfig` (`solospec_adapter_path`, `solospec_block_size`, `solospec_tree_nodes`, `solospec_carry_top_k`, `solospec_draft_experts`, `solospec_use_litetree`, `solospec_hedge_weight`, `solospec_one_pass`).
  - Leave `kMaxTokensPerStep = 8` untouched so existing `Mtp`/`DFlash`/`Inkling2`/`DeepSeekV41` contracts don't churn.
- **New Qwen4 modules & kernels (strict `qw4_*` prefixes):**
  - `src/models/qwen4/qwen4_solospec.hpp` / `.cpp`: adapter + LiteTree safetensors loader, `TreePlan32` builder, carry shift state machine, GDN 4-slot DFS scheduler (pure C++20 host logic unit/property-tested without GPU).
  - `src/models/qwen4/kernels/qw4_solospec_kernels.hpp`
  - `src/models/qwen4/kernels/qw4_solospec_lora_mma.cu` (`*_mma.cu` fast-math): runtime fused LoRA `y += scale * B(A x)` with row range + TP=2 support.
  - `src/models/qwen4/kernels/qw4_solospec_draft_screen.cu` (`*_screen.cu` fast-math): soft carry embed, block-shared MoE router (Eq. 9), bidirectional block attention (+ sparse tile capture/select), LiteTree 2-gram scorer.
  - `src/models/qwen4/kernels/qw4_solospec_verify_exact.cu` (`*_exact.cu` IEEE-strict): `TreePlan32` GDN 4-slot DFS + replay, conv tree, KV compact, exact `T=0`/`T>0` sample-and-match + top-`k` carry export.
- **Rollback env flags:** `STATOR_NO_V26_SOLOSPEC_{GRAPHS,BLOCK_MOE,CARRY,SPARSE_DRAFT,LITETREE}=1`.
- **Property tests (`tests/property/`):**
  - `prop_qwen4_solospec_tree32.cpp`: exhaustive/randomized proof that 4 GDN scratch slots suffice for any `R <= 32` tree & any `keep_node`, plus `anc_mask` & carry-shift invariants.
  - `prop_qwen4_solospec_kernels.cpp`: LoRA equivalence vs reference, block-shared MoE Eq. 9 invariants (reserve guarantees, gate sum = 1), bidirectional mask isolation, and `T=0`/`T>0` sample-and-match unbiasedness.
  - `prop_qwen4_solospec_parity.cpp`: tiny-Qwen4 end-to-end `T=0` `off == solospec` bit-exactness across random prompts, forced rejections, stop-in-block, and `TP=2` loopback.

---

## 4. Fleet Training Plan (`spark1` / `spark2` via `fleetq`)

Because NVIDIA has not released a `Qwen4-35B-A3B` SoloSpec adapter, we will train one on our DGX Sparks using SoloSpec's exact online training recipe (Paper §3.4 & ModelOpt PR #3712), tailored for GB10's `121 GiB` unified RAM.

### 4.1 Critical OOM Safety Budget (`121 GiB` Unified RAM per GB10)
Naive BF16 PyTorch loading of `Qwen4-35B-A3B` (`~70 GiB` weights + `19.1 GiB` PLE + activations + optimizer) **would OOM and hang a 121 GiB Spark**. Our trainer enforces a strict sub-`65 GiB` peak per Spark:

| Component | Strategy | Peak RAM / Spark |
|---|---|---:|
| **Frozen Qwen4 base weights** | Keep routed experts & dense linears in **FP8 (`~35.2 GiB`)** or **NVFP4 (`~20.5 GiB`)** with custom dequant-on-the-fly autograd wrapper (frozen base needs no weight grads, only `dX = dY · W`!) | `21–36 GiB` |
| **Unwired `10M` PLE table (`19.1 GiB`)** | CPU `mmap(MADV_RANDOM)` (same as `stator`); only row-0 exact tokens gathered per step (`< 0.5 GiB` active pages) | `< 1 GiB` |
| **LoRA weights + AdamW-8bit + grads** | `r=256` (`228M` params) BF16 weights + 8-bit optimizer states (`r=512`: `~3.8 GiB`) | `~2.0 GiB` |
| **Activations (gradient checkpointing)** | Prefix computed under `torch.no_grad()` once per seq (`4–8` anchor windows reused); backward only on `B=16` draft block with block-shared `8/256` experts | `~6–10 GiB` |
| **PyTorch CUDA allocator + OS floor** | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `earlyoom` active (`>= 10 GiB` OS floor) | `~15 GiB` |
| **Total Peak (`--takes-down` standing vLLM)** | **Safe margin: `57–76 GiB` free on `121 GiB` GB10** | **`45–64 GiB`** |

*Note:* Training jobs will request `fleetq run --host spark1,spark2 --mem spark1=72,spark2=72 --takes-down ...` (or single-Spark `--host spark2 --mem 72 --takes-down retro` when `spark1` is busy), polling `free -g` on startup and aborting if `< 10 GiB` available.

### 4.2 Exact Target-Matched Greedy Corpus Generation (Using `stator-serve`)
SoloSpec requires completions generated **greedily (`T=0`) by the exact target quantization** (ModelOpt doc: *"those of another base, even another quantization of the same model, are not"*).
- **Our advantage:** Run our own `stator-serve` (`v0.24.0`, `TP=2 --spec mtp`, `217–360 tok/s`) against a curated prompt mix (math, code, chat, STEM, agentic/tool-calling, 50% thinking-on / 50% thinking-off, prompts `8..4096` tokens, completions up to `4096` tokens, filtering out `mask_id = 248077`) to generate `~25K–50K` sequences (`~50M–100M` completion tokens) stored on `/mnt/models/solospec/qwen4-corpus/` (`15 TB` free NFS; never on `spark1 /`).
- **Estimated wall time:** `~50M` tokens at `~250 tok/s` batch-16 (`~350 tok/s` agg) ≈ **`~35–40 hours`** (or **`~6–8 hours`** for a `10M`-token Pilot corpus of `10K` prompts to validate the pipeline first!).

### 4.3 Online Training Objective & Recipe (`tools/solospec/train_qwen4.py`)
Exact match to `NVlabs/SoloSpec/train/solospec_train/loss.py`:
- **Loss:** `L = 2.7 · L_EL + 0.3 · L_CE`
  - `L_EL = mean(1 - E[L] / n)` where `a_k = sum_v min(q_k(v), p_k(v))` and `E[L] = sum_j prod_{k<=j} a_k` over the **active set** (accepted prefix + first rejected position, stopping at EOS).
  - `L_CE`: position-decayed cross-entropy (`exp(-γ j)`) against the verifier's greedy token on active positions.
- **Draft conditions during training (MUST match `stator` runtime 1-for-1):**
  - Block size `B = 16`, top-`10` verifier soft-token carry, block-shared `8/256` MoE routing (Eq. 9), zero PLE delta on draft rows `1..15`, causal GDN (read-only state) + bidirectional block attention.
- **Staged Training Schedule (honest GB10 wall-clock estimates):**
  1. **Stage 0 — Synthetic / Overfit Sanity (`100` steps, `< 15 min`):** Verify gradients, loss convergence, active-set masking, zero NaNs, and `< 65 GiB` RAM peak on `spark2`.
  2. **Stage 1 — Pilot Adapter (`5,000` steps, `r=256`, `~10M` corpus, `~6–10 hrs` on `2× Spark DDP`):** Target `AL >= 4.0`. Export `adapter_model.safetensors`, benchmark live in `stator` vs `--spec off` and `--spec mtp`, and inspect `TP=1` vs `TP=2` roofline before committing multi-day compute!
  3. **Stage 2 — Full Adapter (`30,000–60,000` steps, `r=512 → SVD 256`, `~50M–100M` corpus, checkpointed every `1K` steps across overnight `fleetq` slots):** Target `AL >= 5.0–5.5`.
  4. **Stage 3 — LiteTree Head (`~1–2 hrs` on 1 Spark):** Log served `stator` draft trees on training prompts (`100K` trees), train the `2.6M` 2-gram LiteTree scorer (`tools/solospec/train_litetree.py`), export `litetree/head.safetensors`.
  5. **Stage 4 (Optional Follow-On) — One-Pass Adapter:** Re-run Stage 2 with packed `V + D` (`16 + 16 = 32` rows) one-pass mask specifically to cut `TP=2` RoCEv2 RTTs in half (`160 → 80` RTTs/block).

---

## 5. Phased Execution Roadmap

| Phase | Deliverable | Where | Gate before Next Phase |
|---|---|---|---|
| **Phase 1: Worktree & Runtime Core** | Create `.worktrees/solospec-qwen4/`, add `SpecMode::SoloSpec`, `qwen4_solospec.{hpp,cpp}`, `TreePlan32`, `qw4_solospec_*` kernels (`lora`, `draft_screen`, `verify_exact`), unit & property tests. | Local + `spark1`/`spark2` `fleetq` build (`-j4`) | `0` warnings (`-DSTATOR_WERROR=ON`), all `ctest` + `prop_qwen4_solospec_*` pass, synthetic LoRA **`T=0` `off == solospec` 0-bit diff** on tiny & 35B Qwen4, microbench draft/verify ms measured. |
| **Phase 2: Pilot Corpus & Trainer** | `tools/solospec/gen_corpus.py` (via `stator-serve`), `tools/solospec/train_qwen4.py` (FP8/NVFP4 frozen base + LoRA + unwired PLE), Stage 0 sanity (`100` steps) + Stage 1 Pilot (`5K` steps, `r=256`). | `/mnt/models/solospec/` + `spark1,spark2` via `fleetq` | Peak RAM `<= 65 GiB`, pilot adapter `AL >= 4.0`, live `stator` `localeval` A/B (`off` vs `mtp` vs `solospec`) on `1K / 4K / 32K` logged to `unanimis`. |
| **Phase 3: Full Adapter + LiteTree + Optimization** | Stage 2 full LoRA (`30K–60K` steps + SVD to `r=256`), Stage 3 LiteTree head (`2.6M`), CUDA Graphs + draft sparse attention (`32K–128K`) + `TP=2` integration. | `.worktrees/solospec-qwen4/` + `spark1,spark2` | `localeval` + `GSM8K-50` (`>= 0.96`) + `KL21` + `T=0` `4/4` parity; merge to `main` after `qwen4_dflash` lands cleanly. |
| **Phase 4: One-Pass Upgrade (`TP=2` Unlock)** | Enable `solospec_one_pass=true` (`V+D` packed forward, `~80` RoCE RTTs) + one-pass adapter training if Phase 2/3 shows `TP=2` RTT-bound. | Follow-on worktree | Paired A-B-B-A `localeval` win over two-pass on `TP=2` & `TP=1`. |

---

## 6. Key Risks & Mitigations

1. **GB10 training speed vs multi-day convergence:** At `~59 TFLOPS` BF16 per Spark, `30K–60K` steps is a multi-day overnight workload. **Mitigation:** Gate on the `5K`-step Pilot (`~6–10 hrs`) + live `stator` microbench first so we measure real `AL` and real `ms/block` on GB10 before burning full training budget.
2. **PyTorch Qwen4 custom ops (GDN + 4-stream HC + QSA + PLE):** HuggingFace Qwen4 eager PyTorch must match `stator`'s exact Qwen4 math (especially GDN causal draft, 4-stream HC, and zero-PLE on draft rows). **Mitigation:** Validate the PyTorch forward pass against `stator`'s `debug_forward` (`collect_layers`) to `<= 1e-3` max-diff on short prompts BEFORE running step 1 of training.
3. **`TP=2` two-pass RoCE RTT overhead:** Two-pass adds `~80` RoCEv2 RTTs (`~1 ms`) per block. **Mitigation:** Design one-pass row-selective LoRA and `V+D` masks into the kernels in Phase 1 so upgrading to one-pass in Phase 4 requires zero kernel rewrites.
4. **Coexistence with in-flight `qwen4_dflash` on `main`:** Do all SoloSpec work in `.worktrees/solospec-qwen4/` branched from clean `HEAD` (`2bd63e6`), keeping `include/stator/types.hpp` edits minimal and easy to rebase once `qwen4_dflash` commits.
