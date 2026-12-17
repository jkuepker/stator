# DeepSeek-V4.1-Flash-1214 (`stator` `v0.24.0`) — Authoritative Math & Layout Contracts

- **Model**: `deepseek-ai/DeepSeek-V4.1-Flash` (`1214` release) quantized in `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000` (`Mia-AiLab-EXL3-2.5bpw`, EXL3 v1.7.1 `mul1`, 41 safetensors shards, `171.27 GiB` total) + local-NVMe Engram shards (`engram-l{1,14}-r{0,1}of2.bin`, `95 GiB/rank`).
- **Target platform**: `2× DGX Spark (GB10, sm_121a)` `TP=2` over ConnectX-7 RoCE (`world = 2`, `rank ∈ {0, 1}`).
- **Scope**: Text-only v1 (skip `vision.*`, `aligner.*`, `image_*`, `*.ffn.gate.bias_vl`, and `*.attn.compressor.ape`).
- **Ground-truth sources verified on `spark1`**:
  - `/mnt/models/dsv41-1214/Mia-AiLab-EXL3-2.5bpw/{config.json, model.safetensors.index.json}` and real shard tensor headers/data
  - `~/.cache/dsv41-tensorfold/triton-ref-c4646171/src/tensorfold/{cuda/exl3, families/deepseek_v41/cuda}/`
  - `~/code/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/zig/patches-upstream/{0001-float-linear-engram-wkv.patch, 0002-exl3-v2-markov-and-ape.patch}`
  - `~/.cache/dsv41-tensorfold/{engram-1214-r0/, assets-Mia-AiLab-EXL3-2.5bpw-ctx1048576/engram-token-map.bin}`
- **Reference oracle**: `tools/eval/dsv41_reference.py` (pure Python/NumPy, self-tested against real 1214 EXL3 tiles).

---

## 0. Model Geometry & 1214 Checkpoint Inventory

### 0.1 Architecture Constants (`config.json -> text_config`)

| Parameter | Value | Notes |
|---|---:|---|
| `vocab_size` ($V$) | `129280` | `bos=0`, `eos=1`, `pad=2`, `image_token_id=129264`; $V / 2 = 64640$ (`64640 % 128 == 0`) |
| `hidden_size` ($D$) | `5120` | $D / 128 = 40$ Hadamard blocks |
| `num_hidden_layers` ($L$) | `40` | Encoder: `0..19`, Decoder: `20..39` |
| `num_attention_heads` ($H$) | `64` | `32` local heads per rank at `TP=2` |
| `num_key_value_heads` | `1` | Shared $K = V$ latent row of dim `512` |
| `head_dim` ($D_h$) | `512` | `448` NoPE + `64` RoPE (`qk_rope_head_dim = 64`) |
| `q_lora_rank` | `1280` | `wq_a: 5120 -> 1280`, `wq_b: 1280 -> 32768` |
| `o_lora_rank` | `1024` | `o_groups = 8`; each group `wo_a.slice.g: 4096 -> 1024` (`8` heads $\times$ `512` = `4096`) |
| `wo_b` | `8192 -> 5120` | Concatenates all `8 * 1024 = 8192` group outputs |
| `rms_norm_eps` ($\epsilon$) | `1e-20` | Used in RMSNorm, mHC norms, compressor norm, indexer `k_norm`, Engram gate norm |
| `max_position_embeddings` | `1048576` | 1M context |
| `rope_theta` | `10000` | Plain RoPE on SWA-only layers (`ratio == 0`: layers `0, 1` and `mtp.0..2`) |
| `compress_rope_theta` | `160000` | YaRN ($\text{factor}=16$, $\text{orig}=65536$, $\beta_{\text{fast}}=32$, $\beta_{\text{slow}}=1$) on `ratio > 0` layers (`2..39`) |
| `sliding_window` ($W_{\text{swa}}$) | `128` | Window $[ \max(\text{lo}, q - 127), q ]$ (128 positions inclusive) |
| `compress_ratios` | `[0,0, 2×18, 1×20, 0×3]` | `0` = SWA only; `2` = encoder layers `2..19`; `1` = decoder layers `20..39`; `0` = `mtp.0..2` |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | Own compressor (`wkv`, `wgate` if ratio=2, `norm`), compressed KV cache, indexer `wk`/`k_norm` |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | Own indexer query `wq_b` + `weights_proj` |
| `index_n_heads`, `index_head_dim`, `index_topk` | `32`, `128`, `512` | Lightning indexer dimensions |
| `candidate_source_layer_id` | `20` | Publishes top `2048` candidate blocks of size `8` (`16384` positions) for reindex layers `24, 28, 32, 36` |
| `hc_mult`, `hc_sinkhorn_iters`, `hc_eps` | `4`, `20`, `1e-6` | Single-Pass delayed mHC; `hc_post_alpha = 2.0` |
| `n_routed_experts`, `num_experts_per_tok`, `n_shared_experts` | `384`, `6`, `1` | Backbone MoE; `moe_intermediate_size = 2304`, `routed_scaling_factor = 1.5`, `swiglu_limit = 10.0` |
| `engram_layer_ids` | `[1, 14]` | `engram_num_embeddings = [384006168, 384016682]`, `max_ngram = 4`, `vocab = 16000000`, `heads = 8`, `head_dim = 256`, `compressed_vocab = 99092`, `pad = 2` |
| `num_nextn_predict_layers` | `3` | DSpark `mtp.0..2`: `dspark_block_size = 5`, `noise_id = 128799`, `target_layer_ids = [37, 38, 39]`, `markov_rank = 256`, `128` routed experts `top-3` + `1` shared |

### 0.2 1214 Checkpoint Tensor Inventory & Quirks

The `Mia-AiLab-EXL3-2.5bpw` checkpoint (`quantization_config.version = "1.7.1"`, `codebook = "mul1"`, `avg_bits = 2.53`) contains `192,457` tensors across 41 shards. **Important 1214 quirks verified directly from shard headers**:

1. **Mixed EXL3 bit-widths** (inferred strictly from `trellis.shape[-1] / 16`, never hardcoded by layer index):
   - **`2.5 bpw`** (`trellis.shape[-1] == 40`): all backbone routed experts `layers.0..39.ffn.experts.0..383.{w1,w2,w3}`.
   - **`3.0 bpw`** (`trellis.shape[-1] == 48`): all DSpark `mtp.0..2` EXL3 tensors (`attn.*`, `ffn.experts.0..127.*`, `ffn.shared_experts.*`, `mtp.0.main_proj`).
   - **`5.0 bpw`** (`trellis.shape[-1] == 80`): all backbone attention linears (`wq_a`, `wq_b`, `wkv`, `wo_a.slice.0..7`, `wo_b`) and backbone `ffn.shared_experts.{w1,w2,w3}`.
   - **`6.0 bpw`** (`trellis.shape[-1] == 96`): `head` (`lm_head`, `K=5120, N=129280`) and `layers.{2,8,14,20,24,28,32,36}.attn.indexer.wq_b` (`K=1280, N=4096`).
2. **Plain `F16` linears (NOT EXL3 in 1214!)**:
   - `layers.{1,14}.engram.wkv.weight`: `F16 [25600, 6144]` (row-major `[N, K]`, i.e., `y = x @ W.T`).
   - `layers.{2,8,14,20}.attn.compressor.wkv.weight`: `F16 [512, 5120]` (`y = x @ W.T`).
   - `layers.{2,8,14}.attn.compressor.wgate.weight`: `F16 [512, 5120]` (`y = x @ W.T`).
   - `layers.{2,8,14,20}.attn.indexer.wk.weight`: `F16 [128, 512]` (`y = x @ W.T`).
   - Loaders/packers MUST accept either EXL3 or plain float weights for these projections (matching upstream patch `0001-float-linear-engram-wkv.patch`).
3. **1214 DSpark Markov head naming**:
   - `mtp.2.markov_head.markov_w1.weight`: `BF16 [129280, 256]` (alias: `markov_head.embed.weight`).
   - `mtp.2.markov_head.markov_w2.weight`: `F16 [129280, 256]` (alias: `markov_head.head.weight`; cast to `BF16` at load/pack).
   - `mtp.2.confidence_head.proj.weight`: `F16 [1, 5376]` (`5120 + 256`, cast to `F32 [5376]`).
   - `mtp.0.main_proj.{trellis,suh,svh,mul1}` (`3 bpw`, `K=15360, N=5120`), `mtp.0.main_norm.weight` (`BF16 [5120]`), `mtp.2.norm.weight` (`BF16 [5120]`).
4. **Dtype normalization rules at load** (matching vLLM / TensorFold reference):
   - `*.ffn.gate.weight` (`F16 [E, 5120]`) and `*.attn.indexer.weights_proj.weight` (`F16 [32, 5120]`): rounded to `BF16` once at load.
   - `*.ffn.gate.bias` (`F16 [E]`): promoted to `F32 [E]`.
   - All norms (`*_norm.weight`, `norm.weight`), `hc_*_{fn,base,scale}`, `attn_sink`: stored/consumed in `F32`.
   - `engram.q_weight`, `engram.k_weight` (`BF16 [4, 5120]`): pre-multiplied once at load into `engram.qk = fp32(bf16(q_weight)) * fp32(bf16(k_weight))` (`F32 [4, 5120]`, exact since two 8-bit mantissas fit in 24-bit FP32 mantissa).
5. **Ignored tensors for text-only v1 (`--skip-vision`)**:
   - `vision.*`, `aligner.*`, `image_start`, `image_end`, `image_newline`, `*.ffn.gate.bias_vl`, and `*.attn.compressor.ape` (`F32 [2, 512]` / `[1, 512]`, explicitly ignored by text engine per upstream patch `0002-exl3-v2-markov-and-ape.patch`).

---

## 1. EXL3 v3 `mul1` Trellis Quantization Contract

### 1.1 Storage Layout

Each EXL3 linear layer representing $y = x W$ with $W \in \mathbb{R}^{K \times N}$ ($K, N$ multiples of `128`) consists of:
- `<p>.trellis`: `int16 [K/16, N/16, 16 * bpw]` (contiguous row-major over 16×16 tiles). Let $K_2 = 2 \cdot \text{bpw} \in \{2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16\}$. Each 16×16 tile holds `256` values packed into `8 * K2` `uint16` words, equivalently `4 * K2` little-endian `uint32` words:
  $$\text{word}[w] = \text{u16}[2w] \mid (\text{u16}[2w + 1] \ll 16), \quad w \in [0, 4 K_2).$$
  The tile forms a circular big-endian bitstream of length $R_{\text{bits}} = 128 K_2$ bits, where bit 0 is bit 31 (MSB) of `word[0]` and bit $32w + b$ is bit $31 - b$ of `word[w]`.
- `<p>.suh`: `float16 [K]` — input-side Hadamard sign/scale vector. (Legacy checkpoints may instead have `<p>.su` packed `int16 [K/16]` where bit $b$ of word $w$ set $\Rightarrow -1$, clear $\Rightarrow +1$.)
- `<p>.svh`: `float16 [N]` — output-side Hadamard sign/scale vector.
- `<p>.mul1`: scalar `int32 []` with exact bit pattern `0x83DCD12D` (identifies `CB_MUL1`). All EXL3 tensors in `Mia-AiLab-EXL3-2.5bpw` use `mul1`. (Other ExLlamaV3 codebooks: `mcg` marker `0xCBAC1FED`; no marker $\Rightarrow$ `3inst`.)

### 1.2 16-Bit Trellis State Extraction (Exact Bit-Packing for `bpw ∈ {2.5, 3, 5, 6}`)

Values within a 16×16 tile are ordered in stream index $p \in [0, 256)$. For each $p$, define the exclusive stream end bit $E(p)$:
$$E(p) = \begin{cases} (p + 1) \cdot \text{bpw} & \text{if } K_2 \text{ is even (integer bpw: } 3, 5, 6 \text{)} \\ \lfloor ((p + 1) \cdot K_2 - ((p + 1) \bmod 2)) / 2 \rfloor & \text{if } K_2 \text{ is odd (half-bit bpw: } 2.5 \Rightarrow K_2 = 5 \text{)} \end{cases}$$

Concretely, for `bpw = 2.5` ($K_2 = 5$, $R_{\text{bits}} = 640$ bits, `40` `int16` = `20` `uint32` words per tile):
- $E(0) = 2,\; E(1) = 5,\; E(2) = 7,\; E(3) = 10,\; \dots,\; E(255) = 640$ (alternating step sizes `+2, +3`).
- For `bpw = 3` ($K_2 = 6$, `48` `int16` = `24` `uint32`): $E(p) = 3(p+1)$.
- For `bpw = 5` ($K_2 = 10$, `80` `int16` = `40` `uint32`): $E(p) = 5(p+1)$.
- For `bpw = 6` ($K_2 = 12$, `96` `int16` = `48` `uint32`): $E(p) = 6(p+1)$.

The 16-bit trellis state $s(p) \in [0, 65536)$ is the 16-bit window $[E(p) - 16,\; E(p))$ modulo $R_{\text{bits}}$:
```
first = (E(p) - 16 + R_bits) % R_bits
i0    = first >> 5              # word index in [0, 4*K2)
off   = first & 31              # bit offset from MSB of word[i0]
i1    = (i0 + 1) % (4 * K2)     # circular wrap at tile boundary
pair  = (u64(word[i0]) << 32) | u64(word[i1])
s(p)  = u16((pair >> (48 - off)) & 0xFFFF)
```

### 1.3 `mma.m16n8k16` Tile Position Mapping

Stream index $p = 8 \cdot \text{lane} + j$ ($\text{lane} \in [0, 32)$, $j \in [0, 8)$) maps directly into a warp's two `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` B-operand fragments (`b0` for $n \in [0, 7]$, `b1` for $n \in [8, 15]$):
$$\text{row}_k(p) = 2 (\text{lane} \bmod 4) + (j \bmod 2) + 8 \cdot \lfloor (j \bmod 4) / 2 \rfloor \in [0, 16)$$
$$\text{col}_n(p) = \lfloor \text{lane} / 4 \rfloor + 8 \cdot \lfloor j / 4 \rfloor \in [0, 16)$$

Per-lane word count required to decode all 8 states of `lane` in registers:
- `2.5 bpw` ($K_2=5$): `2` `uint32` words/lane
- `3.0 bpw` ($K_2=6$): `2` `uint32` words/lane
- `5.0 bpw` ($K_2=10$): `3` `uint32` words/lane
- `6.0 bpw` ($K_2=12$): `3` `uint32` words/lane

### 1.4 `mul1` Codebook Formula (Bit-Exact FP16)

For each 16-bit state $s \in [0, 65536)$:
```c
uint32_t x = (s * 0x83DCD12Du) & 0xFFFFFFFFu;   // mod 2^32
// Sum of the 4 unsigned bytes of x, added to 1024 (fp16 bit pattern 0x6400 == 1024.0h exact;
// in CUDA: __dp4a(x, 0x01010101u, 0x6400u) because every byte sum in [0, 1020] adds to the
// 10-bit mantissa of 0x6400 [exponent 2^10, ULP = 1.0] with zero exponent carry!)
uint32_t h_int = 1024u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
// IEEE fp16 constants:
//   0x1EEE = 0.00579071044921875  (exact: 1774 * 2^-18)
//   0xC931 = -10.3828125          (exact: -1329 * 2^-7)
// Exact FMA in fp16 (on GPU: __hfma2(hh, 0x1EEE, 0xC931); in fp64: one RNE rounding to fp16):
half val = __hfma(__ushort_as_half((uint16_t)h_int_fp16_bits), __ushort_as_half(0x1EEE), __ushort_as_half(0xC931));
```
Note on `h_int_fp16_bits`: `0x6400 + byte_sum` is literally the IEEE-754 binary16 encoding of `float(1024 + byte_sum)` for every `byte_sum ∈ [0, 1020]`, because `0x6400` has exponent `25` ($2^{10}$) and mantissa `0`, so adding `0..1020` yields `0x6400..0x67FC` = `1024.0..2044.0` with no carry out of the 10-bit mantissa! Thus `float64(h_int) * fp16(0x1EEE) + fp16(0xC931)` rounded once to `fp16` is **bit-identical** to `__hfma2` for all `65,536` states.

*(For completeness, `mcg` uses `x = s * 0xCBAC1FEDu`, `3inst` uses `x = s * 89226354u + 64248484u`, then `x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u`, returning `fp16(x & 0xFFFF) + fp16(x >> 16)`.)*

### 1.5 Block-128 Sylvester Walsh-Hadamard Transform & Weight Reconstruction

Let $H_{128} \in \{-1, +1\}^{128 \times 128}$ be the standard Sylvester Hadamard matrix:
$$(H_{128})_{i,j} = (-1)^{\operatorname{popcount}(i \mathbin{\&} j)}, \qquad \widetilde{H}_{128} = \frac{1}{\sqrt{128}} H_{128}, \quad \frac{1}{\sqrt{128}} \approx 0.08838834764831845.$$
Notice $\widetilde{H}_{128} = \widetilde{H}_{128}^T = \widetilde{H}_{128}^{-1}$ is symmetric and orthogonal. Let $\mathcal{H}_M = I_{M/128} \otimes \widetilde{H}_{128}$ denote block-diagonal application of $\widetilde{H}_{128}$ to every contiguous block of 128 elements.

With $W_q \in \mathbb{F}_{16}^{K \times N}$ unpacked from `trellis`:
$$W = \operatorname{diag}(\text{suh}) \cdot \mathcal{H}_K \cdot W_q \cdot \mathcal{H}_N \cdot \operatorname{diag}(\text{svh}) \in \mathbb{R}^{K \times N}.$$
In forward inference $y = x W$ (with $x \in \mathbb{R}^{R \times K}$), the runtime NEVER materializes $W$; instead it rotates activations in $O(K \log 128)$ and $O(N \log 128)$:
1. Input pre-rotation: $\tilde{x} = \operatorname{FWHT}_{128}(x \odot \text{suh}) \cdot \frac{1}{\sqrt{128}}$ (cast to `fp16` for MMA).
2. Quantized GEMM / GEMV: $\tilde{y} = \tilde{x} W_q$ (on-the-fly `decode2<CB_MUL1>` into `mma.m16n8k16` FP16 B-fragments, FP32 accumulation).
3. Output post-rotation: $y = \operatorname{FWHT}_{128}(\tilde{y}) \cdot \frac{1}{\sqrt{128}} \odot \text{svh}$.

### 1.6 Exact `TP=2` Slicing Rules for EXL3 Tensors

Because $\mathcal{H}_K$ and $\mathcal{H}_N$ are block-diagonal with **block size 128** (`8` trellis tiles of `16`), **any split boundary along $K$ or $N$ MUST be a multiple of 128** (`kt_per_rank % 8 == 0` or `nt_per_rank % 8 == 0`). When this holds, the sliced EXL3 tensor reconstructs the **exact** submatrix of $W$:
- **Column-split (`"col"`, splits $N$ across $W$ ranks)**:
  - `trellis_r = trellis[:, r * (nt // W) : (r + 1) * (nt // W), :]`
  - `suh_r = suh` (full `[K]`)
  - `svh_r = svh[r * (N // W) : (r + 1) * (N // W)]`
  - `mul1_r = mul1`
- **Row-split (`"row"`, splits $K$ across $W$ ranks; produces partial sum reduced across ranks)**:
  - `trellis_r = trellis[r * (kt // W) : (r + 1) * (kt // W), :, :]`
  - `suh_r = suh[r * (K // W) : (r + 1) * (K // W)]`
  - `svh_r = svh` (full `[N]`)
  - `mul1_r = mul1`

Every DSV4.1 `TP=2` split dimension is divisible by `128`: `V/2 = 64640` (`505×128`), `wq_b N/2 = 16384` (`128×128`), `wo_b K/2 = 4096` (`32×128`), `moe_intermediate_size/2 = 1152` (`9×128`).

---

## 2. Single-Pass Delayed 4-Stream mHC Contract

DeepSeek-V4.1-Flash uses **4 residual streams** $X = [X_0, X_1, X_2, X_3] \in \text{BF16}^{R \times 4D}$ ($4D = 20480$).

### 2.1 Initialization & Sublayer Order

- **Entry** (before layer 0, and before `mtp.0`): embed token $e \in \text{BF16}^{R \times D}$ and replicate identically to all 4 streams: $X = [e, e, e, e] \in \text{BF16}^{R \times 4D}$.
- **Per layer $L \in [0, 39]$** (and `mtp.0..2`):
  1. If $L \in \{1, 14\}$ (Engram): finish previous FFN `post_only`, apply Engram in-place to $X$, then run `site` for `attn` carrying `pre_in = prev_ffn.pre`.
  2. Otherwise, run fused `boundary` after previous FFN (or `site(pre_in=None)` at layer 0) producing `attn` input $u_{\text{attn}}$ and next site's `(pre_a, post_a, comb_a)`.
  3. Run CSA2 attention on $u_{\text{attn}}$ $\to$ gather rank partials `G_attn [W, R, D]`.
  4. Run fused `boundary` after attention using `(pre_a, post_a, comb_a)` and `hc_ffn`, producing updated $X'$, FFN input $u_{\text{ffn}}$, and `(pre_f, post_f, comb_f)`.
  5. Run MoE on $u_{\text{ffn}}$ $\to$ gather rank partials `G_ffn [W, R, D]`.
- **Final boundary** (after layer 39 FFN, or `mtp.2` FFN): apply `post` with `(post_f, comb_f)`, collapse `hidden = collapse(X', pre_f)` in `BF16` (**pre-norm `hidden` is saved for DSpark's confidence head**), then `out = RMSNorm(hidden, norm.weight, eps=1e-20)`.

### 2.2 Exact Equations

At each mHC site (`hc_attn` or `hc_ffn`), parameters are:
- `fn`: `F32 [24, 20480]`
- `base`: `F32 [24]`
- `scale`: `F32 [3]` (`s_pre = scale[0]`, `s_post = scale[1]`, `s_comb = scale[2]`)
- Constants: $\epsilon = 10^{-20}$, $\epsilon_{\text{hc}} = 10^{-6}$, $\alpha_{\text{post}} = 2.0$, $T_{\text{sink}} = 20$.

**Step A — Post update** (on boundaries after sublayer $X$ with previous coefficients `prev = (pre_X, post_X, comb_X)`):
1. Sum TP partials in fixed rank order (`rank 0` first) in FP32, then round once to BF16:
   $$\text{branch} = \operatorname{bf16}\!\left(\sum_{r=0}^{W-1} \operatorname{fp32}(G_r)\right).$$
2. For each output stream $j \in \{0, 1, 2, 3\}$ (note `comb[i, j]` is stored at flat index `i * 4 + j` and multiplies **input** stream $X_i$ into **output** stream $X'_j$):
   $$X'_j = \operatorname{bf16}\!\left(\text{post}_X[j] \cdot \text{branch} + \left(\left(\left(\text{comb}_X[0,j]\, X_0 + \text{comb}_X[1,j]\, X_1\right) + \text{comb}_X[2,j]\, X_2\right) + \text{comb}_X[3,j]\, X_3\right)\right).$$
3. **DSpark stream taps** (at boundaries entering layers `37, 38, 39`):
   $$\text{tap}_L = \operatorname{bf16}\!\left((((X'_0 + X'_1) + X'_2) + X'_3) \cdot 0.25\right).$$

**Step B — Delayed stream collapse & sublayer RMSNorm**:
1. Collapse using the **previous** site's `pre_X` (at layer 0 / `mtp.0` where no prior site exists, `c = X'_0` stream 0):
   $$c = \operatorname{bf16}\!\left(\left(\left(\text{pre}_X[0]\, X'_0 + \text{pre}_X[1]\, X'_1\right) + \text{pre}_X[2]\, X'_2\right) + \text{pre}_X[3]\, X'_3\right).$$
2. Normalize with `norm_w` (`attn_norm.weight`, `ffn_norm.weight`, or final `norm.weight`):
   $$u = \operatorname{bf16}\!\left(\left(c \cdot \operatorname{rsqrt}\!\left(\frac{1}{D}\sum_{d=0}^{D-1} c_d^2 + \epsilon\right)\right) \cdot \text{norm\_w}\right).$$

**Step C — Next site's coefficients (`pre`, `post`, `comb`) with 20-step Sinkhorn**:
1. Flattened stream vector $z = [X'_0, X'_1, X'_2, X'_3] \in \mathbb{R}^{4D}$ (FP32 exact widening of BF16):
   $$\text{mix}_m = \left(\sum_{k=0}^{4D-1} z_k \cdot \text{fn}_{m, k}\right) \cdot \operatorname{rsqrt}\!\left(\frac{1}{4D}\sum_{k=0}^{4D-1} z_k^2 + \epsilon\right), \quad m \in [0, 24).$$
2. Logits and elementwise activations:
   $$\text{pre}[i] = \sigma(\text{mix}_i \cdot s_{\text{pre}} + \text{base}_i) + \epsilon_{\text{hc}}, \quad i \in [0, 4)$$
   $$\text{post}[j] = \alpha_{\text{post}} \cdot \sigma(\text{mix}_{4+j} \cdot s_{\text{post}} + \text{base}_{4+j}), \quad j \in [0, 4)$$
   $$C^{(0)}_{i,j} = \text{mix}_{8 + 4i + j} \cdot s_{\text{comb}} + \text{base}_{8 + 4i + j}, \quad i, j \in [0, 4).$$
3. **20-iteration Sinkhorn-Knopp** (exact order from `mhc.py:_finish_k`):
   - Iteration 1 (row-softmax + $\epsilon_{\text{hc}}$, then column normalization):
     $$E_{i,j} = \exp\!\left(C^{(0)}_{i,j} - \max_{j'} C^{(0)}_{i,j'}\right), \quad M_{i,j} \leftarrow \frac{E_{i,j}}{\sum_{j'} E_{i,j'}} + \epsilon_{\text{hc}}, \quad M_{i,j} \leftarrow \frac{M_{i,j}}{\sum_{i'} M_{i',j} + \epsilon_{\text{hc}}}.$$
   - Iterations 2..20 (repeat `19` times):
     $$M_{i,j} \leftarrow \frac{M_{i,j}}{\sum_{j'} M_{i,j'} + \epsilon_{\text{hc}}}, \qquad M_{i,j} \leftarrow \frac{M_{i,j}}{\sum_{i'} M_{i',j} + \epsilon_{\text{hc}}}.$$
   - Store $\text{comb}[4i + j] = M_{i,j}$.

### 2.3 Exact RMSNorm Rule

Non-mHC RMSNorms (`q_norm`, `kv_norm`, `main_norm`, `mtp.2.norm`) compute sum-of-squares and `rsqrt(mean(x^2) + 1e-20)` in **FP64**, multiply `(x * r) * w` in FP64, and narrow `fp64 -> fp32 -> bf16`. (Compressor norm and indexer `k_norm` compute in FP32 with $\epsilon = 10^{-20}$.)

---

## 3. CSA2 Attention, Hierarchical Sparse Indexer & CED Contract

### 3.1 Per-Layer Role Topology

Every layer $L \in [0, 39]$ has one of four roles derived from `config.json`:

| Layers | Section | `ratio` | Role | `kv_source` | `index_source` | Candidates | RoPE Table |
|---|---|---:|---|---|---|---|---|
| `0, 1` | Encoder | `0` | `swa` | `None` | `None` | — | Plain (`theta=10000`) |
| `2, 8, 14` | Encoder | `2` | `full` | `L` | `L` | — | YaRN x16 (`theta=160000`) |
| `3..7, 9..13, 15..19` | Encoder | `2` | `reuse` | `2 / 8 / 14` | `2 / 8 / 14` | — | YaRN x16 (`theta=160000`) |
| `20` | Decoder | `1` | `full` | `20` | `20` | **write** (`2048` blk × `8`) | YaRN x16 (`theta=160000`) |
| `21..23, 25..27, 29..31, 33..35, 37..39` | Decoder | `1` | `reuse` | `20` | `20/24/28/32/36` | — | YaRN x16 (`theta=160000`) |
| `24, 28, 32, 36` | Decoder | `1` | `reindex` | `20` | `L` | **read** (layer 20 cands) | YaRN x16 (`theta=160000`) |
| `mtp.0..2` | DSpark | `0` | `swa` | `None` | `None` | — | Plain (`theta=10000`) |

### 3.2 RoPE & DeepSeek YaRN

- Applied to the **last `64` dims** of every `512`-dim query/KV vector and every `128`-dim index query/key vector, using **GPT-J interleaved pairs** `(x[..., lo + 2k], x[..., lo + 2k + 1])`:
  $$\text{forward}(p):\; (e', o') = (e \cos\theta - o \sin\theta,\; o \cos\theta + e \sin\theta), \qquad \text{inverse}(p):\; \sin \to -\sin.$$
- **Pair frequencies** (`32` pairs for $d_{\text{rope}} = 64$, `fp32`):
  - Plain (`ratio == 0`): $f_k = \text{base}^{-2k / 64}$ with $\text{base} = 10000$.
  - DeepSeek YaRN (`ratio > 0`): $\text{base} = 160000$, $\text{factor} = 16$, $L_0 = 65536$, $\beta_{\text{fast}} = 32$, $\beta_{\text{slow}} = 1$, $\text{mscale} = 1.0$:
    $$\text{corr}(r) = \frac{d_{\text{rope}} \ln(L_0 / (2\pi r))}{2 \ln(\text{base})}, \quad \text{lo} = \max(0, \lfloor\text{corr}(\beta_{\text{fast}})\rfloor), \quad \text{hi} = \min(d_{\text{rope}} - 1, \lceil\text{corr}(\beta_{\text{slow}})\rceil)$$
    $$\text{ramp}_k = \operatorname{clamp}\!\left(\frac{k - \text{lo}}{\text{hi} - \text{lo}}, 0, 1\right), \quad \text{mask}_k = 1 - \text{ramp}_k, \quad f_k = \frac{1 - \text{mask}_k}{\text{factor} \cdot \text{base}^{2k/64}} + \frac{\text{mask}_k}{\text{base}^{2k/64}}.$$
  - Angles: $\theta_{t,k} = \operatorname{fp32}(t) \cdot \operatorname{fp32}(f_k)$.

### 3.3 Projections, Compression & Index Key Storage

Given normed attention input $x \in \text{BF16}^{R \times 5120}$ at token positions $q$:
1. **Shared query & SWA KV projections**:
   - $q_r = \operatorname{bf16}(\operatorname{RMSNorm}(x W_{q,a}, w_{q\text{-norm}}))$ (`[R, 1280]`)
   - $\text{kv} = \operatorname{bf16}(\operatorname{RMSNorm}(x W_{kv}, w_{kv\text{-norm}}))$ (`[R, 512]`)
   - $q = \operatorname{bf16}(\operatorname{RoPE}_q(\operatorname{reshape}(q_r W_{q,b}, [R, H_{\text{local}}, 512])))$ (**NO per-head Q-norm** in V4.1!)
   - SWA cache write (every layer): apply forward $\operatorname{RoPE}_q$ to $\text{kv}$ at position $q$, quantize to 584 B record (§3.6), store at ring slot $q \bmod \text{ring}$.
2. **Compressor** (only on `kv_source` layers `2, 8, 14, 20`):
   - **Ratio 2 (`layers 2, 8, 14`)**: compute `kv_c = comp_wkv(x)` (`[R, 512]`) and `sc_c = comp_wgate(x)` (`[R, 512]`) in FP32. Maintain 1-row `carry [1024]` holding `[kv_c | sc_c]` of position $P - 1$. A group of 2 closes whenever $(q + 1) \bmod 2 == 0$ (odd $q$), pooling positions $(q - 1, q)$ with per-dimension 2-way softmax:
     $$\text{peak}_d = \max(s_{a,d}, s_{b,d}), \quad w_a = e^{s_{a,d} - \text{peak}_d}, \quad w_b = e^{s_{b,d} - \text{peak}_d}, \quad \text{pooled}_d = \frac{k_{a,d} w_a + k_{b,d} w_b}{w_a + w_b}.$$
   - **Ratio 1 (`layer 20`)**: every position $q$ closes immediately with $\text{pooled} = \operatorname{comp\_wkv}(x)$ (`[R, 512]`).
   - Normalize: $\text{lat} = \operatorname{bf16}(\operatorname{RMSNorm}(\text{pooled}, w_{\text{comp-norm}}, \epsilon=10^{-20}))$ (`[512]`).
   - Compressed KV write at compressed index $j = \lfloor q / r \rfloor$: apply forward YaRN RoPE at the **group's first position** $t_{\text{grp}} = \lfloor q / r \rfloor \cdot r$, quantize to 584 B FP8 record (§3.6), store in `comp[L][j]`.
   - Index key write at compressed index $j = \lfloor q / r \rfloor$:
     $$k_{\text{idx}} = \operatorname{bf16}\!\left(\operatorname{RoPE}_{t_{\text{grp}}}\!\left(\operatorname{bf16}\!\left(\operatorname{RMSNorm}(\text{lat} W_{k,\text{idx}}, w_{k\text{-norm}}, \epsilon=10^{-20})\right)\right)\right) \in \text{BF16}^{128}$$
     (stored as `BF16 [128]` or optional per-token FP8 `uint8 [132]`, §3.6). Note: `index_k` RoPE rotates the **last 64 of 128 dims** at $t_{\text{grp}}$.

### 3.4 Hierarchical Lightning Indexer (`index_source` layers `2, 8, 14, 20, 24, 28, 32, 36`)

For a query row at position $q$ with ratio $r$, the number of visible compressed rows is:
$$n_{\text{vis}}(q) = \left\lfloor \frac{q + 1}{r} \right\rfloor.$$
Compute:
- $q_I = \operatorname{bf16}(\operatorname{RoPE}_q(\operatorname{reshape}(q_r W_{q,b}^{\text{idx}}, [R, 32, 128])))$ (rotates last 64 dims at $q$, YaRN table).
- $w_I = \operatorname{fp32}(\operatorname{bf16}(x W_{\text{wp}})) \in \mathbb{R}^{R \times 32}$.
- Per-key score for visible compressed position $j < n_{\text{vis}}(q)$:
  $$s_j = \sum_{h=0}^{31} \frac{w_{I,h}}{\sqrt{32}} \cdot \max\!\left(0,\; \frac{q_{I,h} \cdot k_{\text{idx}, j}}{\sqrt{128}}\right).$$
- **Deterministic tie-breaking**: select the top `512` visible positions ordered by `(score descending, position j ascending)`, then sort selected positions **ascending** (padded with `-1` when $n_{\text{vis}} < 512$). Encoding into a unique `int64` sort key `(ordered_fp32_bits(s_j) << 32) + (0x7FFFFFFF - j)` guarantees bit-exact implementation-independent ties.
- **Layer 20 Candidate Source**: partition visible positions into blocks of `B = 8` (`b = 0 .. ceil(n_vis / 8) - 1`). Block score is $S_b = \max_{j \in [8b, \min(8b+8, n_{\text{vis}}))} s_j$, with the **newest block** $b_{\text{last}} = \lfloor (n_{\text{vis}} - 1) / 8 \rfloor$ **pinned to $+\infty$**. Select the top `2048` blocks by `(S_b descending, b ascending)`, sorted ascending.
- **Reindex Layers (`24, 28, 32, 36`)**: score layer 20's `ikeys` **only** at the $\le 2048 \times 8 = 16384$ candidate positions published by layer 20, then select top `512`.
- **Reuse Layers**: reuse the latest `index_source`'s top-512 selection directly (no indexer compute).

### 3.5 CSA2 Attention Core, Sinks, Inverse RoPE & Grouped Output Projection

For query row at position $q$ with local heads $h \in [0, 32)$ (`q[h] ∈ BF16^512`):
1. **Key/Value set** ($K = V$, 512-dim rows dequantized from 584 B FP8 records to exact BF16):
   - Selected compressed rows from `comp[kv_source]` (up to `512` rows in ascending position order; empty for `ratio == 0`).
   - SWA ring rows from layer `L`'s own ring for positions $p \in [\max(\text{lo}, q - 127, 0),\; q]$ (up to `128` rows; for DSpark non-causal draft blocks, see §6.2).
2. **Attention with Per-Head Sink** (scale $= 1 / \sqrt{512}$, sink weight $\text{sink}_h \in \mathbb{F}_{32}$):
   $$s_{h,i} = \frac{q_h \cdot k_i}{\sqrt{512}}, \qquad m_h = \max\!\left(\max_i s_{h,i},\; \text{sink}_h\right),$$
   $$p_{h,i} = \exp(s_{h,i} - m_h), \qquad Z_h = \sum_i p_{h,i} + \exp(\text{sink}_h - m_h), \qquad \tilde{o}_h = \frac{1}{Z_h} \sum_i p_{h,i} \, k_i.$$
   *(The sink acts as an extra virtual key with logit $\text{sink}_h$ and value $\mathbf{0}$.)*
3. **Inverse RoPE on Attention Output (CRITICAL!)**:
   Because $K = V$ was stored with forward RoPE on its last 64 dims, apply **inverse RoPE at query position $q$** to the last 64 dims of $\tilde{o}_h$ for every head $h$, then cast to BF16:
   $$o_h = \operatorname{bf16}\!\left(\operatorname{RoPE}_q^{-1}(\tilde{o}_h)\right) \in \text{BF16}^{512}.$$
4. **Grouped Output Projection (`o_groups = 8`, `4` groups per rank at `TP=2`)**:
   - Reshape rank's 32 heads into `4` groups of `8` heads each: $o^{(g)} \in \text{BF16}^{R \times 4096}$ for $g \in \{4r, 4r+1, 4r+2, 4r+3\}$.
   - Project each group independently: $z^{(g)} = \operatorname{bf16}(o^{(g)} W_{o,a}^{(g)}) \in \text{BF16}^{R \times 1024}$.
   - Concatenate $z = [z^{(4r)}, z^{(4r+1)}, z^{(4r+2)}, z^{(4r+3)}] \in \text{BF16}^{R \times 4096}$.
   - Compute rank partial output: $\text{part}_r = z W_{o,b}^{(r)} \in \mathbb{F}_{32}^{R \times 5120}$ (exchanged across ranks and summed in mHC boundary).

### 3.6 KV Cache & Index Key FP8 Quantization Formats (Exact Bit Definitions)

- **KV Row Record (`584` bytes = `576` value bytes + `8` scale bytes)** — used for BOTH SWA rings and compressed KV caches:
  - Dims `[0..448)` (NoPE): partitioned into `7` tiles of `64` elements (`NT = 7, TILE = 64`). For tile $t$:
    $$\text{amax}_t = \max\!\left(10^{-4},\; \max_{i \in [64t, 64t+64)} |x_i|\right).$$
    Let `bits = float32_to_bits(amax_t)`. The smallest integer exponent $e$ such that $\text{amax}_t \le 448 \cdot 2^e$ is computed purely from IEEE-754 bits:
    $$e = ((\text{bits} \gg 23) \mathbin{\&} \text{0xFF}) - 135 + \mathbf{1}[(\text{bits} \mathbin{\&} \text{0x7FFFFF}) > \text{0x600000}].$$
    Store scale byte `scales[t] = uint8(e + 127)` (UE8M0, `scales[7] = 0` padding), and quantize `values[64t : 64t+64] = fp8_e4m3fn(x * 2^{-e})`.
  - Dims `[448..512)` (RoPE, `64` dims): stored **unquantized as `BF16`** in `values[448 : 576]` (`128` bytes).
  - **Dequantization**: `nope = fp32(fp8_e4m3fn(values[0:448])) * 2^(scales[t] - 127)` (exact in BF16!), concatenated with `bf16(values[448:576])`.
- **Optional FP8 Index Key Record (`132` bytes)** (`BF16 [128]` default; FP8 `uint8 [132]` when compressed):
  - Same `e = key_exponent(max(1e-4, amax(k)))` over all `128` dims; bytes `[0:128]` = `fp8_e4m3fn(k * 2^{-e})`, bytes `[128:132]` = `fp32(2^e)` little-endian.

### 3.7 CED Bounded Replay Prefill (`layers 0..19` Encoder vs `layers 20..39` Decoder)

DeepSeek-V4.1-Flash uses **Cache-Efficient Decoding (CED)** prefill for a prompt of $n$ tokens (prefilling `[0, n - 1)`; the last token `n - 1` runs as the first full verify row):
1. **Encoder Pass** (over all prefill chunks of `[0, n - 1)`):
   - Run encoder layers `0..19` in full (exact state in encoder SWA rings, ratio-2 compressed KV caches at layers `2, 8, 14`, ratio-2 carries, and Engram lookback).
   - At layer `20` (decoder start): run **ONLY** layer 20's mHC boundary (`attn_norm` input $u_{20}$ and coefficients) and layer 20's **compressor** (`comp_wkv` $\to$ `comp[20]` + `ikeys[20]`). **Skip** layers `20..39` attention & MoE completely (~2× prefill speedup!).
   - **Stash**: retain the last `KEEP = min(n - 1, 127)` rows entering layer 20 (`lo`, `x [m, 4D]`, `out [m, D]`, `pre [m, 4]`, `post [m, 4]`, `comb [m, 16]`, `ids`).
2. **Decoder Replay Pass** (once at prompt end):
   - Let $R_0 = \max(0, n - 128)$. Run decoder layers `20..39` over the stashed rows `[R_0, n - 1)` with:
     - Layer 20's compressor **skipped** (`comp_done = True`, already stored by encoder pass).
     - Every decoder layer's SWA lower bound clamped to `lo = R_0` (so decoder SWA rings are populated cleanly for `[R_0, n - 1)`).
     - DSpark taps collected at layers `37, 38, 39` to populate DSpark context rings.
   - Note: for prompts with $n \le 128$, $R_0 = 0$ and CED replay is **bit-identical** to a full 40-layer prefill.
3. **Decode / Verify**: token `n - 1` and all subsequent generated tokens run all 40 layers normally (with decoder SWA lower bound $\max(R_0, q - 127)$ until $q - 127 \ge R_0$).

---

## 4. Mixture-of-Experts (MoE) Contract

Applies to backbone layers `0..39` (`E = 384`, `K_top = 6`, `1` shared) and DSpark layers `mtp.0..2` (`E = 128`, `K_top = 3`, `1` shared), both with `moe_intermediate_size = 2304`, `routed_scaling_factor = 1.5`, `swiglu_limit = 10.0`.

### 4.1 `sqrtsoftplus` + `noaux_tc` Router

Given normed FFN input $x \in \text{BF16}^{R \times 5120}$, router weight $W_g \in \text{BF16}^{E \times 5120}$, selection bias $b \in \mathbb{F}_{32}^{E}$:
1. Logits in FP32: $\ell_e = \sum_{k=0}^{5119} \operatorname{fp32}(x_k) \cdot \operatorname{fp32}(W_{g, e, k})$.
2. Numerically stable $\operatorname{softplus}$ and square-root score (CRITICAL for $z < -16.6$ where `log(1 + exp(z))` underflows to `0` and causes `0/0 = NaN`!):
   $$\operatorname{softplus}(z) = \begin{cases} z & z > 20.0 \\ \log(1 + e^z) & -10.0 \le z \le 20.0 \\ e^z - \tfrac{1}{2} e^{2z} & z < -10.0 \end{cases}, \qquad s_e = \sqrt{\operatorname{softplus}(\ell_e)}.$$
3. Selection (`noaux_tc`): choose top-$K_{\text{top}}$ experts maximizing `s_e + b_e`, breaking ties by **lower expert id**:
   $$\text{pick} = \operatorname{TopK}_{e \in [0, E)}(s_e + b_e).$$
   **The bias `b_e` ONLY chooses; it NEVER enters the routing weights!**
4. Renormalized routing weights (`norm_topk_prob = true`, `routed_scaling_factor = 1.5`):
   $$w_i = 1.5 \cdot \frac{s_{\text{pick}_i}}{\sum_{j=0}^{K_{\text{top}}-1} s_{\text{pick}_j}}, \quad i \in [0, K_{\text{top}}).$$
5. Shared expert appended as slot $K_{\text{top}}$ with expert table index $E$ and fixed weight $w_{\text{shared}} = 1.0$.

### 4.2 Expert SwiGLU with Asymmetric `swiglu_limit = 10.0`

Each expert (routed or shared) has `w1` (gate, $5120 \to 2304$, col-split to `1152`/rank), `w3` (up, $5120 \to 2304$, col-split to `1152`/rank), and `w2` (down, $2304 \to 5120$, row-split from `1152`/rank):
$$g = \min(x W_1,\; 10.0) \qquad (\text{upper clamp ONLY!})$$
$$u = \operatorname{clamp}(x W_3,\; -10.0,\; +10.0) \qquad (\text{symmetric clamp } [-10, +10])$$
$$a = \operatorname{SiLU}(g) \odot u = \frac{g}{1 + e^{-g}} \odot u$$
$$\text{part}_r = \sum_{i=0}^{K_{\text{top}}-1} w_i \cdot (a_{\text{pick}_i} W_{2,\text{pick}_i}^{(r)}) + 1.0 \cdot (a_{\text{shared}} W_{2,\text{shared}}^{(r)}) \in \mathbb{F}_{32}^{R \times 5120}.$$
Rank partials $\text{part}_0, \text{part}_1$ are exchanged and summed rank-0-first in the following mHC boundary.

---

## 5. Engram Contract (`layers 1, 14`)

Engram is a giant N-gram embedding lookup table injected into the 4 residual streams **before** `attn_norm` on layers `1` and `14`. **Note: DeepSeek-V4.1-Flash has NO conv1d inside Engram** (unlike some earlier prototypes) — it uses direct `wkv` projection + normalized cosine-like gated stream fusion.

### 5.1 Vocabulary Compression & `engram-token-map.bin` (`DSENGR01`)

Raw token ids (`0..129279`) map to `99,092` compressed token ids via tokenizer NFKC $\to$ NFD $\to$ StripAccents $\to$ Lowercase $\to$ whitespace collapse/strip (with `" "` preserved as single space; replacement-char `` falls back to raw token string), deduplicated in ascending token-id order. `engram_pad_token_id = 2` maps to `pad_c = token_map[2]`.

The pre-computed file on `spark1` (`~/.cache/dsv41-tensorfold/assets-Mia-AiLab-EXL3-2.5bpw-ctx1048576/engram-token-map.bin`, `517,680` bytes) has exact little-endian binary layout:
- Header (`96` bytes):
  - `[0..8)`: magic `b"DSENGR01"`
  - `[8..32)`: `6 × u32`: `raw_vocab=129280`, `compressed_vocab=99092`, `pad=2`, `max_ngram=4`, `n_heads=8`, `n_layers=2`
  - `[32..64)`: `tokenizer_sha256` (32 B)
  - `[64..96)`: `config_sha256` (32 B)
- Per-layer metadata (`n_layers = 2`, `232` bytes each, at offsets `96` and `328`):
  - `u32 layer_id` (`1`, `14`)
  - `u32 total_rows` (`384006168`, `384016682`)
  - `u64 multipliers[4]`
  - `u32 primes[24]`
  - `u32 offsets[24]`
- Token map (`517,120` bytes, at offset `560`):
  - `u32 token_map[129280]` (values in `[0, 99091]`).

### 5.2 Deterministic N-Gram Hashing (`n = 2, 3, 4`, `8` Heads/Order = `24` Columns)

- **Primes & offsets**: iterating `layer_id ∈ (1, 14)`, `order ∈ (2, 3, 4)`, `head ∈ (0..7)`, each prime is the smallest prime $\ge 16{,}000{,}000$ not yet used by any previous `(layer, order, head)` (restarting the search counter at `16,000,000` for each `(layer, order)` while skipping already-seen primes). `offsets[li, c] = sum(primes[li, :c])`.
  - Layer 1: `primes[0] = 16000057 .. primes[23] = 16000463`, `total = 384,006,168`, rank-0/1 split at `offsets[12] = 192,001,740`.
  - Layer 14: `primes[0] = 16000477 .. primes[23] = 16000889`, `total = 384,016,682`, rank-0/1 split at `offsets[12] = 192,007,016`.
- **Multipliers**: for each `layer_id`, `bound = (INT64_MAX // 99092) // 2 = 46539278464587`, draw `v = numpy.random.default_rng(10007 * layer_id).integers(0, bound, size=(4,), dtype=int64)`, then `mult = 2 * v + 1` (odd `int64`):
  - Layer 1: `[76632096046245, 4839876093313, 35959672319349, 73987337458391]`
  - Layer 14: `[67716810739261, 51510806800915, 30921347202721, 82619226485591]`
- **Rolling XOR Hash** (signed 64-bit two's complement wrapping multiplication; Python/C non-negative modulo `((rolling % p) + p) % p` — note NumPy/Python `%` on negative `int64` returns `[0, p)`!):
  Maintain a `lookback` of the last `3` compressed token ids (`DEAD = -1` for image/virtual tokens $\ge V$). Concatenate `src = [lookback..., compress(ids)]`. For each token at index `idx` in `src` and each Engram layer `li`:
  ```python
  blocked = False
  rolling = int64(0)
  for s in (0, 1, 2, 3):        # s = 0 is current token; s = 1..3 produce n = 2..4
      j = idx - s
      if j < 0 or src[j] == DEAD:
          blocked = True
      val = pad_c if blocked else src[j]
      rolling = rolling ^ int64(val * mult[li, s])   # wrapping int64 multiply
      if s > 0:
          for h in range(8):
              c = (s - 1) * 8 + h
              row_id[li, c] = (rolling % primes[li, c]) + offsets[li, c]   # Python floor-mod in [0, p)
  ```
  **CRITICAL**: In C++/CUDA, `rolling` can become negative after `int64` wraparound! C++ `%` is truncated (returns negative for negative dividend), whereas Python/NumPy/Torch `%` is **floored** (always in `[0, prime)`). In C++, MUST write:
  ```cpp
  int64_t rem = rolling % prime;
  if (rem < 0) rem += prime;
  int64_t row_id = rem + offset;
  ```

### 5.3 Local-NVMe Packed Engram Binary Format (`DSV1EN41`)

Staged on `spark1:~/.cache/dsv41-tensorfold/engram-1214-r0/` (rank 0) and `spark2` (rank 1):
- Files: `engram-l1-r0of2.bin` (`50,688,463,456` B), `engram-l14-r0of2.bin` (`50,689,856,320` B), `engram-manifest.json`.
- **4096-byte page-aligned header** (`6 × u64` little-endian at bytes `[0..48)`, zero-padded to `4096`):
  - `[0..8)`: magic `0x31344E4531565344` (`b"DSV1EN41"`)
  - `[8..16)`: `u64 layer_id` (`1` or `14`)
  - `[16..24)`: `u64 lo` (inclusive first global row owned by this rank; rank 0: `0`, rank 1: `offsets[12]`)
  - `[24..32)`: `u64 hi` (exclusive end global row; rank 0: `offsets[12]`, rank 1: `total`)
  - `[32..40)`: `u64 total` (`384006168` for L1, `384016682` for L14)
  - `[40..48)`: `u64 row_bytes` (`264`)
- **Row data** starting at byte offset `4096`:
  - Global row `r ∈ [lo, hi)` resides at byte offset `4096 + (r - lo) * 264`.
  - Each `264`-byte record is:
    - Bytes `[0..256)`: `256` `FP8_E4M3FN` values (`uint8`)
    - Bytes `[256..264)`: `8` `UE8M0` exponent bytes (`uint8`), one scale per 32 values.
  - **Dequantization** to `BF16`: for $i \in [0, 256)$, scale $S = \text{bitcast\_f32}(\text{uint32}(\text{rec}[256 + \lfloor i / 32 \rfloor]) \ll 23)$ (`0.0` if byte is `0`, else $2^{\text{byte}-127}$), value $v_i = \operatorname{bf16}(\operatorname{fp32}(\text{e4m3fn}(\text{rec}[i])) \cdot S)$.
- **TP=2 sharding & access**:
  - Rank 0 owns hash columns `0..11` (`[0, offsets[12])`), Rank 1 owns columns `12..23` (`[offsets[12], total)`).
  - Read via `mmap(PROT_READ, MAP_PRIVATE)` + `MADV_RANDOM` (or `O_DIRECT` sector-aligned `preadv` for prefetch), gather the `12 × 264 = 3168` B/token across ranks via AllGather $\to$ `[R, 24, 264]` raw bytes, dequantize to `e ∈ BF16^{R × 6144}`.

### 5.4 Engram Projection & Gated Residual Stream Injection

Executed between layer $L-1$'s FFN `post_only` and layer $L$'s `attn` `site`:
1. Replicated linear projection (`wkv.weight` is `F16 [25600, 6144]` in 1214):
   $$\text{kv} = \operatorname{bf16}(e W_{kv,\text{eng}}^T) \in \text{BF16}^{R \times 5D},$$
   partitioned into 4 stream keys $\text{key}_h = \text{kv}[:, hD : (h+1)D]$ ($h \in [0, 4)$) and 1 shared value $\text{val} = \text{kv}[:, 4D : 5D]$.
2. Precomputed `qk[h] = fp32(bf16(q_weight[h])) * fp32(bf16(k_weight[h]))` (`[4, D]`).
3. For each stream $h \in \{0, 1, 2, 3\}$ (FP32 accumulation, $\epsilon = 10^{-20}$, $\text{clamp} = 10^{-6}$, $\sqrt{D} = \sqrt{5120}$):
   $$r_{x,h} = \operatorname{rsqrt}\!\left(\frac{1}{D}\sum_{d=0}^{D-1} x_{h,d}^2 + \epsilon\right), \qquad r_{k,h} = \operatorname{rsqrt}\!\left(\frac{1}{D}\sum_{d=0}^{D-1} \text{key}_{h,d}^2 + \epsilon\right)$$
   $$\text{dot}_h = \frac{\left(\sum_{d=0}^{D-1} (x_{h,d} \cdot \text{qk}_{h,d}) \cdot \text{key}_{h,d}\right) \cdot r_{x,h} \cdot r_{k,h}}{\sqrt{D}}$$
   $$g_h = \sigma\!\left(\operatorname{sign}(\text{dot}_h) \cdot \sqrt{\max(|\text{dot}_h|,\; 10^{-6})}\right) \cdot \text{keep}$$
   where $\text{keep} = 1.0$ for text tokens (`0.0` for image tokens), and $\operatorname{sign}(\text{dot}_h) = -1$ if $\text{dot}_h < 0$ else $+1$.
4. In-place stream update:
   $$x_h \leftarrow \operatorname{bf16}(x_h + g_h \cdot \text{val}), \quad h \in \{0, 1, 2, 3\}.$$

---

## 6. 3-Layer DSpark Speculative Drafter Contract (`mtp.0..2`)

### 6.1 Target Feature Taps & Context Ring Ingestion

- During target forward, mHC boundaries entering layers `37, 38, 39` write stream means $\text{tap}_{37}, \text{tap}_{38}, \text{tap}_{39} \in \text{BF16}^{R \times 5120}$.
- On commit of accepted tokens, concatenate $\text{taps} = [\text{tap}_{37}, \text{tap}_{38}, \text{tap}_{39}] \in \text{BF16}^{n_c \times 15360}$ and project once (replicated):
  $$\text{main\_x} = \operatorname{bf16}\!\left(\operatorname{RMSNorm}(\text{taps} \cdot W_{\text{main\_proj}},\; w_{\text{main\_norm}}, \epsilon=10^{-20})\right) \in \text{BF16}^{n_c \times 5120}.$$
- For each draft block $b \in \{0, 1, 2\}$ (`mtp.b`), compute $\text{kv}_b = \operatorname{bf16}(\operatorname{RMSNorm}(\text{main\_x} \cdot W_{kv}^{(b)}, w_{kv\text{-norm}}^{(b)}))$, apply plain RoPE (`theta=10000`) at each committed token's position, and store into block $b$'s SWA ring (size $\ge 128 + 5$, power of 2, e.g. `256`). Only the last `128` committed rows are needed.

### 6.2 Draft Block Forward (Non-Causal Window)

For a slot whose pending anchor token sits at position $P$, with block size $N = 5$ (`dspark_block_size = 5`) and noise token `128799` (`dspark_noise_token_id`):
1. Input token ids: `block_ids = [anchor, 128799, 128799, 128799, 128799]` at positions `P, P+1, P+2, P+3, P+4`.
2. Embed (using target `embed.weight`, TP-summed) and replicate to 4 streams.
3. Run 3 blocks `mtp.0..2` (same mHC, CSA2 `swa`, and `128`-expert `top-3` + `1`-shared MoE as backbone, all `3 bpw` EXL3):
   - **Non-causal DSpark attention window**: every draft row $i \in [0, N)$ attends to ALL `min(P, 128)` committed context rows at positions $[\max(P - 128, 0), P - 1]$ (passed via the compressed-list slots) **PLUS** all $N$ draft block rows at positions $[P, P + N - 1]$ (bidirectionally across the 5-token draft block!).
   - Plain RoPE (`theta = 10000`) + inverse RoPE on output + `attn_sink`.
4. Final boundary (`mhc.final` with `mtp.2.norm.weight`): saves pre-norm collapsed hidden $h_i \in \text{BF16}^{5120}$ and normed $u_i \in \text{BF16}^{5120}$.
5. Project through target's `head` (`lm_head`, 6 bpw col-split across ranks) $\to$ base logits $b_i \in \mathbb{F}_{32}^{V/2}$ per rank. Each rank picks its top $K_c$ candidates (e.g., $K_c = 64$, total $C = 128 \le 128$) by `(logit desc, token_id asc)` and AllGathers `(cand_id, base_logit)`.

### 6.3 Sequential Markov Chain, Confidence Head & Keyed Draft Sampling

Both ranks hold replicated `markov_w1 [V, 256]`, `markov_w2 [V, 256]` (both BF16), and `conf_w [5376]` (`F32`, `[5120 + 256]`).
Initialize `prev = anchor`. For draft index $i = 0 \dots N-1$ (predicting token at absolute position `pos0 + i = P + 1 + i`):
1. Markov bias (computed over the $C$ candidates only):
   $$\text{me}_i = \text{markov\_w1}[\text{prev}] \in \text{BF16}^{256}, \qquad z_i[c] = \text{base}_i[c] + \text{markov\_w2}[\text{cand}_i[c]] \cdot \text{me}_i \quad (\text{FP32 dot}).$$
2. Token choice $\text{tok}_i$:
   - Greedy ($T = 0$): argmax over `(z_i[c] desc, cand_i[c] asc)`.
   - Sampled ($T > 0$): rank by `(z_i desc, id asc)`, apply `top_k`, `top_p` (before `min_p`), `min_p`, then argmax of $z_i[c] / T - \log(-\log u(\text{seed}, P + 1 + i, \text{cand}_i[c]))$ using SplitMix64 keyed uniform $u \in (0, 1)$ (or exact rejection sampling in `stator`'s Mode B).
3. Confidence score (used for adaptive draft truncation; never affects exactness):
   $$\text{conf}_i = \sigma\!\left(\sum_{d=0}^{5119} w_{\text{conf}}[d] \cdot h_i[d] + \sum_{r=0}^{255} w_{\text{conf}}[5120 + r] \cdot \text{me}_i[r]\right).$$
4. Advance `prev = tok_i`.

### 6.4 Lossless Verification

Target verifies `[anchor, d_1, ..., d_k]` in one causal forward at positions `P .. P+k`. Because every kernel is row-invariant (`G0`), row $i$ is bit-identical to serial decode whenever `d_1..d_i` match the target's choices `c_0..c_{i-1}`. Accept the longest matching prefix $a$, emit `c_0..c_a` (`a + 1` tokens), update KV/carry/Engram-lookback/DSpark-rings from rows `0..a` only.

---

## 7. Exact `TP=2` Tensor Sharding & Collective Communication Table

All split boundaries are multiples of `128` (EXL3 Hadamard block size).

| Tensor Pattern | Full Shape / Dtype | EXL3 bpw | `TP=2` Rule (`rank r ∈ {0, 1}`) | Per-Rank Shape |
|---|---|---:|---|---|
| `embed.weight` | `[129280, 5120]` BF16 | plain | **Row-split vocab** `[r*64640:(r+1)*64640, :]` | `[64640, 5120]` |
| `head.{trellis,suh,svh,mul1}` | `K=5120, N=129280` | `6.0` | **Col-split vocab** (`trellis[:, r*4040:(r+1)*4040]`, `svh[r*64640:...]`) | `K=5120, N=64640` |
| `*.attn.wq_a` | `K=5120, N=1280` | `5.0` (`3.0` mtp) | Replicated whole | `K=5120, N=1280` |
| `*.attn.wkv` | `K=5120, N=512` | `5.0` (`3.0` mtp) | Replicated whole | `K=5120, N=512` |
| `*.attn.wq_b` | `K=1280, N=32768` | `5.0` (`3.0` mtp) | **Col-split heads** (`trellis[:, r*1024:(r+1)*1024]`, `svh[r*16384:...]`) | `K=1280, N=16384` |
| `*.attn.attn_sink` | `[64]` F32 | plain | **Slice heads** `[r*32:(r+1)*32]` | `[32]` |
| `*.attn.wo_a.slice.{0..7}` | `8 × (K=4096, N=1024)` | `5.0` (`3.0` mtp) | **Group-split**: rank `r` owns `slice.{4r..4r+3}` whole | `4 × (K=4096, N=1024)` |
| `*.attn.wo_b` | `K=8192, N=5120` | `5.0` (`3.0` mtp) | **Row-split** (`trellis[r*256:(r+1)*256, :]`, `suh[r*4096:...]`) | `K=4096, N=5120` |
| `*.attn.{q_norm,kv_norm}.weight` | `[1280]`, `[512]` BF16 | plain | Replicated whole (stored F32) | full |
| `layers.{2,8,14,20}.attn.compressor.*` | `wkv [512,5120]`, `wgate [512,5120]`, `norm [512]` | plain F16/BF16 | Replicated whole | full |
| `layers.{2,8,14,20,24,28,32,36}.attn.indexer.wq_b` | `K=1280, N=4096` | `6.0` | Replicated whole | `K=1280, N=4096` |
| `layers.{...}.attn.indexer.{wk,k_norm,weights_proj}` | `[128,512]`, `[128]`, `[32,5120]` | plain F16/BF16 | Replicated whole | full |
| `*.ffn.gate.{weight,bias}` | `[384/128, 5120]`, `[384/128]` | plain F16 | Replicated whole (`weight` BF16, `bias` F32) | full |
| `*.ffn.experts.E.{w1,w3}` | `K=5120, N=2304` | `2.5` (`3.0` mtp) | **Col-split inter** (`trellis[:, r*72:(r+1)*72]`, `svh[r*1152:...]`) | `K=5120, N=1152` |
| `*.ffn.experts.E.w2` | `K=2304, N=5120` | `2.5` (`3.0` mtp) | **Row-split inter** (`trellis[r*72:(r+1)*72, :]`, `suh[r*1152:...]`) | `K=1152, N=5120` |
| `*.ffn.shared_experts.{w1,w3}` | `K=5120, N=2304` | `5.0` (`3.0` mtp) | **Col-split inter** (`N=1152`/rank) | `K=5120, N=1152` |
| `*.ffn.shared_experts.w2` | `K=2304, N=5120` | `5.0` (`3.0` mtp) | **Row-split inter** (`K=1152`/rank) | `K=1152, N=5120` |
| `*.hc_{attn,ffn}_{fn,base,scale}` | `[24,20480]`, `[24]`, `[3]` F32 | plain | Replicated whole | full |
| `*.{attn_norm,ffn_norm}.weight`, `norm.weight` | `[5120]` BF16 | plain | Replicated whole (stored F32) | full |
| `layers.{1,14}.engram.{wkv,q_weight,k_weight}` | `[25600,6144]` F16, `2×[4,5120]` BF16 | plain | Replicated whole (`qk` pre-multiplied F32) | full |
| `engram-l{1,14}-r{0,1}of2.bin` (NVMe) | `384M × 264 B` | FP8+UE8M0 | **Head-split**: rank 0 = cols `0..11`, rank 1 = cols `12..23` | `~47.2 GiB/layer/rank` |
| `mtp.0.main_proj`, `mtp.0.main_norm`, `mtp.2.norm` | `K=15360, N=5120` (`3.0`), `[5120]` | `3.0` / plain | Replicated whole | full |
| `mtp.2.markov_head.{markov_w1,markov_w2}` | `[129280, 256]` BF16/F16 | plain | Replicated whole (both BF16 at runtime) | full |
| `mtp.2.confidence_head.proj.weight` | `[1, 5376]` F16 | plain | Replicated whole (F32 `[5376]`) | full |

### Collective Communication Sites per Step (`R` rows, `D = 5120`)

To guarantee **bit-identical streams on both ranks** (`rank 0 + rank 1` in fixed rank order, never non-associative arbitrary-order AllReduce), each collective is an **AllGather** of rank partials (or deterministic fixed-order sum):
1. **Embedding** (1×/step): AllGather `[R, 5120]` BF16 (only the owning rank has non-zero row) $\to$ rank-order sum (`10 KB/row`).
2. **Engram** (layers `1, 14` — 2×/step): AllGather `[R, 12, 264]` uint8 raw NVMe records (`3.17 KB/row`).
3. **Attention `wo_b`** (40×/step backbone + 3×/step DSpark): AllGather `[R, 5120]` BF16 partials (`10 KB/row`), summed rank-0-first inside the fused FFN mHC boundary.
4. **MoE `w2`** (40×/step backbone + 3×/step DSpark): AllGather `[R, 5120]` BF16 partials (`10 KB/row`), summed rank-0-first inside the next layer's Attn mHC boundary.
5. **Logits / Sampling** (1×/step): local top-1 (`argmax` pair `(val, global_id)`) or top-K candidates (`K=64` for DSpark) AllGather (`< 1 KB/row`).

Total wire traffic per decode step (40 backbone layers, `R=1`): `1 + 2*0.3 + 80 = ~82` tiny `10 KB` AllGathers (`~0.82 MB/token`), latency-dominated over ConnectX-7 RoCE.

---

## 8. Numerics, Row-Invariance & Real-Weight Verification Checksums

### 8.1 G0/G1 Invariance Requirements

- **G0 (Rows-exact)**: With `strict_rows_exact = true`, every kernel (EXL3 GEMV/GEMM, mHC, RMSNorm, RoPE, CSA2 compressor/indexer/attention, MoE router/experts, Engram dequant/fuse) must compute row $t$ independently of $R$ and of all other rows (fixed K-reduction order, fixed tile/chunk order, deterministic tie-breaking by lower id/position). Row $t$ of an $R$-row verify pass (`R = 1..8`) is **bit-identical** to 1-row decode at `pos0 + t`.
- **G1 (`T = 0` spec parity)**: DSpark off vs on produces **0-bit-diff identical** tokens.
- **FP compilation**: Only prefill MMA kernels (`*_mma.cu`, `*_prefill.cu`) may use fast math where explicitly permitted; all decode/verify kernels, mHC, RMSNorm, router, Engram, CSA2 indexer/attention, and sampler compile **IEEE-strict**.

### 8.2 Verified Real-Weight EXL3 `mul1` Golden Checksums (`Mia-AiLab-EXL3-2.5bpw`)

Verified against `tensorfold.cuda.exl3.format` on `spark1` (first `8×8` trellis tiles = `128×128` Hadamard block; `wq1` = unpacked `16×16` tile `[0, 0]`; `w` = full `128×128` dequantized FP64 matrix):

| Tensor Prefix | `bpw` | `wq1[0, 0]` | `sum(wq1)` | `‖wq1‖₂` | `sum(W₁₂₈)` | `‖W₁₂₈‖₂` |
|---|---:|---:|---:|---:|---:|---:|
| `layers.0.ffn.experts.0.w1` | `2.5` | `0.390625` | `3.416877746582e+00` | `1.626133597806e+01` | `1.277956634317e+00` | `2.703217917304e+00` |
| `mtp.0.ffn.experts.0.w1` | `3.0` | `-0.31982421875` | `-1.417025756836e+01` | `1.474438254433e+01` | `-7.842902736558e-02` | `7.604458685922e+00` |
| `layers.0.attn.wkv` | `5.0` | `-0.455322265625` | `8.403755187988e+00` | `1.369617684035e+01` | `2.541893500280e+00` | `2.942892029297e+00` |
| `head` | `6.0` | `-0.062744140625` | `-7.995971679688e+00` | `8.616572280079e+00` | `-1.472759778319e+02` | `1.816850182053e+01` |

Exact `tile00` `int16` arrays and `wq1` verification vectors for all four bit-widths (`2.5`, `3.0`, `5.0`, `6.0`) are embedded and self-tested in `tools/eval/dsv41_reference.py`.
