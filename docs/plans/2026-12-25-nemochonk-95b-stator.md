# Architecture Plan: `NemoChonk-Nano-95B-A7B-Preview` (+ Built-in MTP) on `stator` (`2× DGX Spark GB10`, `sm_121a`, `TP=2` RoCEv2)

- **Date:** `2026-12-25`
- **Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (text-only v1; vision encoder `3.11 GiB` skipped)
- **Authoritative References:**
  - `/opt/code/magneto/docs/plans/2026-12-18-nemochonk-architecture.md`
  - `/opt/code/magneto/models/nemochonk/` (`config.hpp`, `weights_nemochonk.hpp`, `nemochonk_graph.{hpp,cpp}`, `nemochonk_state.{hpp,cpp}`, `nemochonk_engine.cpp`, `kernels/nemochonk_*.{hpp,hip}`)
  - `/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py`
  - `third_party/armature/src/tokenizer/{nemochonk_loader.cpp,nemochonk_specials.hpp,templates/nemochonk_template.cpp,parsers/nemochonk_parser.cpp}`
- **Stator Identity:**
  - `ModelFamily::NemoChonk = 5` (`--family nemochonk`, matches `armature::format` `STATOR01` wire ID `5` and `armature::families::kNemoChonk`)
  - `TokenizerKind::NemoChonkTekken = 6` (maps to `armature::tokenizers::kHfBpeNemoChonk`)
  - Kernel prefix: **`nc_*`** (enforced by `scripts/check_kernel_prefixes.sh`)
  - Module directories: `src/models/nemochonk/`, `src/models/nemochonk/kernels/`, `tools/packers/nemochonk/`, `tests/nemochonk/`
  - Rollback flags: `STATOR_NO_NC_*=1` (latched at init; cross-checked in TP handshake)

---

## 1. Geometry & GB10 `TP=2` Memory Budget (`spark1` + `spark2`)

Each DGX Spark (`GB10`) has **121 GiB** coherent unified LPDDR5X (`~273 GB/s` theoretical, `~221–229 GB/s` sustained D2D/read), **48 SMs**, `sm_121a` (Blackwell warp-level MMA; **zero `tcgen05` / TMEM**). Standing services: `spark1-architect` (`34 GiB`, `~82 GiB` free), `spark2-coder` (`64 GiB`, `~52 GiB` free).

| Parameter | Full Value | `TP=2` Per Rank | Notes |
|---|---:|---:|---|
| `n_layers` (sublayers) | `72` | `72` | `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` |
| Blocks (`blocks_of_sublayers`) | `40` | `40` | `32` GDP (`M`) + `8` DSA (`*`); `4` Dense (`-`) + `28` Shortcut MoE (`E`) |
| `dim` | `3072` | `3072` | `rms_norm_eps = 1e-5` (plain `x * w`) |
| `vocab_size` | `262144` | `131072` | Tekken v15 (`1000` specials + `261144` BPE), vocab-sharded `embed` & `output` |
| `num_residuals` | `3` | `3` | Wide residual (`wide_embedding = false`, `max_forget = 0.1f`) |
| Dense FFN `hidden_dim` | `12288` | `6144` | Sublayers `1, 3, 69, 71`, `clamped_relu2(x, 16.0f)` |
| **GDP** (`M`, 32 blocks) | `nh=24, dk=128, dv=64, H_r=3, K=4` | `nh=12` | `q=1536, k=4608, v=2304, conv_C=8448, o=768` per rank (head-major `[h][r][d]`) |
| **DSA** (`*`, 8 blocks, NoPE) | `nq=16, nkv=1, hd=256` | `nq=8, nkv=1` | Indexer (`ih=4, ihd=128, topk=2048, ln_eps=1e-6`) + KV replicated |
| **Shortcut Latent MoE** (`E`, 28 blocks) | `E=512, topk=10, lat=768, I=4096` | `I_local=2048` | OCP MXFP4 (E2M1 + UE8M0 block-32), `routed_scale=3.16`, `shared_I_local=2048` |
| **Built-in MTP** (`mtp_layers.0`) | `n_layers=1, depth=3` | `nq=8, I_local=2048` | Single-stream DSA + Shortcut MoE; `mtp_linear` column-split `[3072, 3072]`/rank |

**Per-Rank Unified Memory Footprint (`TP=2`, `O_DIRECT` zero page-cache double-buffering):**

| Component | BF16 Trunk + MXFP4 (`GiB/rank`) | FP8 Trunk + MXFP4 (`GiB/rank`) |
|---|---:|---:|
| Routed MXFP4 experts (28 MoE + 1 MTP) | `23.11` | `23.11` |
| Dense trunk (GDP + DSA + Dense + Shared + Routers + Latent + Norms) | `3.43` | `1.85` |
| Vocab-sharded `tok_embeddings` + `output` | `1.50` | `1.13` (`lm_head` FP8) |
| GDP state (`4` records/slot × `13.55 MiB`, 4 slots) | `0.21` | `0.21` |
| DSA paged BF16 KV (`9` layers × `2.81 MiB/page`, 32K–64K pool) | `0.36–0.72` | `0.36–0.72` |
| Scratch / workspace (`max_tokens=2048`, MoE, indexer, RoCE) | `0.35` | `0.35` |
| **Total per rank** | **`~29.0–29.3 GiB`** | **`~27.0–27.4 GiB`** |
| **Free headroom (`spark1` / `spark2` with services UP)** | **`~55 / ~29 GiB`** | **`~57 / ~31 GiB`** |

Fits comfortably on BOTH Sparks alongside `spark1-architect` (`34 GiB`) and `spark2-coder` (`64 GiB`) while keeping `>= 29 GiB` free (`>> 10 GiB` OOM floor, `earlyoom active`).

---

## 2. `.stator` v2 Bundle Schema & Streaming Packer (`tools/packers/nemochonk/pack_nemochonk.py`)

- **Header:** `STATOR01` v2, `model_family = 5 (NemoChonk)`, `tokenizer_kind = 6 (NemoChonkTekken)`, `weight_tier = 0` (`bf16+mxfp4`), `draft_tier = 1` when MTP is included.
- **TP Packing Modes:**
  - `--tp 1` (single unsharded `.stator` bundle): `NcWeights` slices on load for `tp=1` or `tp=2` (ideal for synthetic `nemochonk-tiny` and single-file tests).
  - `--tp 2 --rank 0|1` (pre-sharded `rank0.stator` / `rank1.stator`): `~28.0 GiB` per file so `spark2` only needs its `28 GiB` shard staged on local NVMe (working around the wedged `spark2:/mnt/models` NFS mount).
- **MXFP4 Routed Expert Packing:**
  - Family-local `kQuantMxfp4G32 = 20`, `DType::FP4_E2M1_PACKED (11)`, `group_size = 32`, `layout = ROW_MAJOR`.
  - Per MoE block `m` (and `mtp_layers.0`):
    - `layers.{m}.experts.w1`: `shape = [E, I_local, latent]`, `data = U8 [E, I_local, latent/2]`, `aux = U8 UE8M0 [E, I_local, latent/32]`.
    - `layers.{m}.experts.w2`: `shape = [E, latent, I_local]`, `data = U8 [E, latent, I_local/2]`, `aux = U8 UE8M0 [E, latent, I_local/32]`.
- **Pack-Time F32 Casts:** Wide-residual `*_logit` (`[3]`), `A_log`, `dt_bias` (`[nh_local]`), and `router_biases` (`[E]`) cast BF16 -> F32 at pack time (`NcWeights` also accepts BF16 and casts on load).
- **MTP Tensors:** Tagged with `kTensorMtpModule` (`mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_norm.weight`, `mtp_linear.weight`, `mtp_layers.0.*`).
- **Skipped:** `vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, `vision_language_adapter.*`, `mm_embeddings.*`, and `*.qscale_*`.
- **Residency (`NcBundleReader`):** Uses `O_DIRECT` + `POSIX_FADV_DONTNEED` (`F_NOCACHE` on macOS) into a single aligned device slab; peak host RAM bounded by the largest single tensor (`<= 768 MiB`).

---

## 3. Exact Verified Math Contract

All equations match `/opt/code/magneto/models/nemochonk/src/nemochonk_graph.hpp` and `tools/gen_nemochonk_tiny_golden.py`:

1. **3-Stream Wide Residual (`S = 3`, `max_forget = 0.1f`, BF16 streams):**
   - Init: `streams[t, s, d] = AllReduce(embed_tp[tok_t, d])`.
   - `read_rmsnorm(S, rl, w)`: `mix = sum_s sigmoid(rl[s]) * f32(S[t, s, d])` (FP32, ascending `s`); `out = bf16(mix * rsqrt(mean(mix^2) + rms_eps) * w)`.
   - `write(S, u, extra, wl, kl)`: `w[s] = 2 * sigmoid(wl[s])`, `r[s] = 1 - max_forget * sigmoid(-kl[s])`, `S = bf16(S * r[s] + (f32(u) + f32(extra)) * w[s])`.
2. **GDP Mixer (`M`, 32 blocks, head-major `[h][r][d]`, heads TP-sharded):**
   - `xn = read_rmsnorm(S, att_read_logit, attention_norm)`.
   - `q, k, v` projected to `[T, q_local | k_local | v_local]`, `gate [T, nh_l*64]`, `dec [T, nh_l]`, `bl [T, nh_l*Hr]`.
   - Causal depthwise Conv1D (`K=4`, no bias, `w[:, 3]` = current token) + SiLU -> split `q, k, v`. Conv state = last `K-1=3` pre-conv BF16 `qkv` rows.
   - FP32 Rank-`H_r` Householder recurrence on FP32 `S_h[64, 128]`:
     - `log_decay = -exp(A_log[h]) * softplus(dec + dt_bias[h])` (`softplus(x) = x < 20 ? log1p(exp(x)) : x`).
     - `q_n = l2norm(q, 1e-6) * rsqrt(128)`, `k_r = l2norm(k_r, 1e-6)`.
     - `r = 0`: `S *= exp(log_decay)`; `r = 0..H_r-1`: `S += sigmoid(bl_r) * (v_r - S @ k_r) k_r^T`; after `r = H_r-1`: `o = bf16(S @ q_n)`.
   - Gated RMSNorm (`norm_before_gate = false`, group = 64, `silu`, `eps = 1e-5`): `y = bf16(RMSNorm_64(o * silu(gate), rms_eps) * o_norm)` -> `wo` partial (`AllReduce`).
3. **DSA Sparse MQA (`*`, 8 blocks, NoPE, Q-heads TP-sharded, KV + Indexer replicated):**
   - `q [T, nq_l, 256]`, `k [T, 256]`, `v [T, 256]`.
   - Indexer: `qi = bf16(LayerNorm(xn, q_input_norm, 1e-6) @ wq_b^T)`, `ki = bf16(LayerNorm(bf16(xn @ indexer.wk^T), k_norm, 1e-6))`, `wi = bf16(xn @ weights_proj^T)`.
   - Write `k, v, ki` into paged DSA pool.
   - Score: `s(t, j) = sum_h (wi[t, h] * (ih * ihd)^-0.5) * max(0, dot(qi[t, h], ki[j]))` for `0 <= j <= pos_t`.
   - Selection: exact dense `[0, pos_t]` if `pos_t + 1 <= topk`; else top-`topk` by `(score desc, j asc)`, emitted in ascending `j` order.
   - BF16 MQA (`scale = 1 / sqrt(hd)`, FP32 online softmax) -> `wo` partial (`AllReduce`).
4. **Shortcut Latent MoE (`E`, 28 blocks) & Fused `TP=2` AllReduce:**
   - **Pre-mixer shortcut read:** `sc = read_rmsnorm(S_pre, shortcut_moe_reader.read_logit, shortcut_moe_pre_norm)` BEFORE writing `mixer_out`.
   - Router: `logits = f32(sc @ moe_gate^T)`, `p = sigmoid(logits)`, `key = (bias_on_logits ? logits : p) + router_biases`, top-10 by `(key desc, id asc)`, `w_k = p[id_k] / sum(p[top]) * 3.16f`.
   - `z = bf16(sc @ down_proj^T)` `[T, 768]` -> MXFP4 routed experts (`w1 [512, I_local, 384]`, stage-1 `clamped_relu2(..., 16.0f)` kept in **FP32**, `w2 [512, 768, I_local/2]`) -> `moe_y_partial [T, 768]`.
   - **Fused `TP=2` RoCEv2 AllReduce:** Concatenate `[moe_y_partial (768) | mixer_out_partial (3072)]` -> ONE `all_reduce_bf16` of `[T, 3840]` (eliminates 28 AllReduces/step!).
   - Write `S = write(S, mixer_out, none, att_wr)` -> `routed = bf16(rmsnorm(moe_y, routed_expert_norm, 1e-5) @ up_proj^T)` -> `xf = read_rmsnorm(S, ffn_read_logit, ffn_norm)` -> `shared = AllReduce(bf16(clamped_relu2(bf16(xf @ sh_w1^T), 16.0f) @ sh_w2^T))` -> `S = write(S, routed, shared, ffn_wr)`.
5. **Dense FFN (`-`, 4 blocks):**
   - Write `mixer_out` -> `xf = read_rmsnorm(S, ffn_read_logit, ffn_norm)` -> `out = AllReduce(bf16(clamped_relu2(bf16(xf @ w1^T), 16.0f) @ w2^T))` -> `S = write(S, out, none, ffn_wr)`.
6. **Final Readout & Vocab-Sharded LM Head:**
   - `h_final = read_rmsnorm(S, wide_residual_readout.read_logit, norm.weight)`.
   - `logits_local = f32(h_final @ output_local^T)` `[T, V/tp]` (FP32, no softcap).
   - `T = 0`: per-rank device argmax (`NaN -> -inf`, lowest id wins ties) -> 1 tiny F32 AllReduce `[2, S, 2]` -> global argmax.
   - `T > 0` / `prompt_logprobs`: gather `[T, V]` F32 logits on rank 0 -> `st_dispatch_sample_*`.
7. **Built-in MTP (`--spec mtp`, `depth = 1..3`, default `3`):**
   - `en = rmsnorm(embed[next_tok], mtp_norm_e)`, `hn = rmsnorm(h_final, mtp_norm_h)`.
   - `x0 = AllReduce(bf16([en | hn]_local @ mtp_linear_local^T))` (TP=2 column-split: rank 0 multiplies `en`, rank 1 multiplies `hn`!).
   - Single-stream residual DSA (`mtp_layers.0`, KV ordinal `num_dsa_layers`) + Shortcut Latent MoE -> `h_next = rmsnorm(h2, mtp_norm)` -> shared vocab-sharded `output` -> device-chained greedy drafts `d_0 .. d_{K-1}` via `nc_mtp_chain_advance`.
   - Verify `[anchor, d_0 .. d_{K-1}]` (`R = 1 + K <= 4`) in ONE rows-exact forward using private GDP spec records (`O(1)` accept swap).

---

## 4. `sm_121a` CUDA Kernel Suite (`src/models/nemochonk/kernels/`, prefix `nc_*`)

| File | Math Mode | Kernels & Guarantees |
|---|---|---|
| `nc_kernels.hpp` | Pure C++20 | All host launchers + POD arg structs (zero `<cuda_runtime.h>`) |
| `nc_wide_gdp_exact.cu` | IEEE-strict | `nc_wide_residual_{init,read_rmsnorm,write,fused}`, `nc_rmsnorm_bf16`, `nc_layernorm_bf16`, `nc_add_bf16`, `nc_embed_gather_tp`, `nc_{pack,split}_qkv_bf16`, `nc_gdp_conv1d_silu_split`, `nc_gdp_householder_step` (8×32-thread blocks/head, register-resident `S`, zero LDS), `nc_gdp_gated_rmsnorm` |
| `nc_linear_exact.cu` | IEEE-strict | `nc_fp8_{quantize_rows,dequant_bf16}`, `nc_gemv_exact` (multi-segment `M <= 16`, BF16/FP8, fixed lane reduction -> 0-bit rows-exact), `nc_argmax_f32`, `nc_mtp_{gather_h,argmax_pack,chain_advance}` |
| `nc_dsa_moe_exact.cu` | IEEE-strict | `nc_clamped_relu2_bf16`, `nc_moe_router_topk`, `nc_mxfp4_dequant_to_f32`, `nc_mxfp4_moe_exact` (SIMT rows-exact + small-M dedup, F32 stage-1), `nc_dsa_kv_cache_write`, `nc_dsa_indexer_topk`, `nc_dsa_sparse_mqa_exact` (split-K `S=16` for `T <= 16`, 0-bit rows-exact) |
| `nc_prefill_mma.cu` | `--use_fast_math` | Expert-grouped MXFP4 MoE prefill: on-device 512-thread bucketing + tile table + `sm_121a` warp-level BF16 `m16n8k16` MMA (zero `tcgen05`, exact hi+lo BF16 split for F32 stage-1 intermediate) + k-ascending reduce |

**Trunk Prefill GEMMs (`T > 16`):** `cublasLtMatmul` (BF16 × BF16 -> BF16/F32 Tensor Cores on GB10; with `--trunk-fp8`, on-the-fly dequant into pre-allocated scratch or FP8 GEMV for `M <= 16`).

**Static & Safety Gates:**
- `0` host / `0` `nvcc` warnings under `-DSTATOR_WERROR=ON`.
- `./scripts/check_kernel_prefixes.sh` passes (`^nc_`).
- `cuobjdump`: **`tcgen05_count = 0`**, **`STACK:0 LOCAL:0`** across every `nc_*` kernel.

---

## 5. Rollback Flags & Verification Gates

- **Rollback flags (latched at init, cross-checked across TP ranks):**
  - `STATOR_NO_NC_CUDA_GRAPHS=1` (disable CUDA Graph capture/replay)
  - `STATOR_NO_NC_FUSE_AR=1` (split `[moe_y | mixer_out]` into 2 separate AllReduces)
  - `STATOR_NO_NC_MOE_MMA=1` (use SIMT `nc_mxfp4_moe_exact` for prefill)
  - `STATOR_NO_NC_TRUNK_FP8=1` (keep trunk weights in BF16)
  - `STATOR_NO_NC_MTP_CHAIN=1` (per-depth MTP loop instead of device chain)
- **Verification Gates:**
  1. **M0 (Scaffold):** Registry, tokenizer (`armature` Tekken v15 + chat template + `[THINK]`/`[TOOL_CALLS]` parser), format enums, CMake targets, `test_registry` + `test_tokenizer` pass.
  2. **M1 (Packer + Config + Loader):** `tools/packers/nemochonk/pack_nemochonk.py` + `tools/tests/test_pack_nemochonk.py` (`nemochonk-tiny` `M-*E` + MTP, `tp=1` & `tp=2` sharding, MXFP4 exact round-trip) + C++ unit & property tests (`tests/nemochonk/test_nc_config_weights.cpp`).
  3. **M2 (CUDA Kernels + Property Tests):** `tests/nemochonk/test_nc_kernels.cu` + `tests/property/prop_nc_kernels.cu` — FP64 CPU oracle parity for every `nc_*` kernel, `R = 1..4` 0-bit rows-exact invariant, MMA prefill parity, `STACK:0 LOCAL:0`, `tcgen05=0`.
  4. **M3 (`nemochonk-tiny` Golden & TP=2 + MTP Parity):** `tests/nemochonk/test_nc_forward.cpp` — loads packed `nemochonk-tiny.stator` (from `magneto/tools/gen_nemochonk_tiny_golden.py` + MTP), verifies prefill & decode logits vs FP64 golden (`max_abs_diff < 2e-2`, `nonfinite == 0`), prefill == 1-by-1 decode, `TP=1 == TP=2` loopback, CUDA Graph == eager 0-bit diff, and `T = 0` `--spec off == --spec mtp` 0-bit parity.
  5. **M4 (Live 95B `TP=2` on `spark1` + `spark2`):** Pack `NemoChonk-Nano-95B-A7B-Preview` -> `rank0.stator` + `rank1.stator` (`~28 GiB` each), stage `rank1.stator` to `spark2` local NVMe, verify live `T = 0` `off == mtp` 0-bit parity, HTTP endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics`, `/slots`, `/server_info`, `/health`), official `localeval speed` (`off` + `mtp`) + `GSM8K` via `fleetq`, update `STATE.md` and message `engine-spec`.
